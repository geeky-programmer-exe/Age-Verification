import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
import torch
from parselmouth.praat import call
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import cnn_lib as CL


TARGETS = ["log_f0", "log_vtl", "artic_rate", "hnr", "tilt_db_oct", "pause_frac"]
COND = {"null resynthesis": (1.0, 0.0, 1.0), "pitch +4 st": (1.0, +4, 1.0), "pitch -4 st": (1.0, -4, 1.0),
        "formants +10% (shorter tract)": (1.10, 0.0, 1.0), "formants -10% (longer tract)": (0.90, 0.0, 1.0),
        "tempo +15% (faster)": (1.0, 0.0, 1 / 1.15), "tempo -15% (slower)": (1.0, 0.0, 1.15)}
PRED = {"pitch +4 st": "-", "pitch -4 st": "+", "formants +10% (shorter tract)": "-", "formants -10% (longer tract)": "+",
        "tempo +15% (faster)": "+", "tempo -15% (slower)": "-"}


def logmel(y_):
    nfft, hop, win = 512, 160, 400
    nfr = 1 + max(0, (len(y_) - win) // hop)
    ix = np.arange(win)[None] + hop * np.arange(nfr)[:, None]
    Pw = np.abs(np.fft.rfft(y_[ix] * np.hanning(win), nfft)) ** 2
    lo, hi = 2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 7800 / 700)
    pts = 700 * (10 ** (np.linspace(lo, hi, 66) / 2595) - 1)
    fr = np.fft.rfftfreq(nfft, 1 / 16000)
    fb = np.stack([np.clip(np.minimum((fr - pts[i]) / (pts[i + 1] - pts[i]), (pts[i + 2] - fr) / (pts[i + 2] - pts[i + 1])), 0, None) for i in range(64)])
    return np.log(Pw @ fb.T + 1e-8).astype(np.float32)


def manipulate(args):
    i, path = args
    yv, sr = sf.read(path, dtype="float32")
    yv = yv.mean(1) if yv.ndim > 1 else yv
    snd = parselmouth.Sound(yv.astype(np.float64), sr)
    f0 = snd.to_pitch(pitch_floor=75, pitch_ceiling=600).selected_array["frequency"]
    med = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0
    out = {}
    for name, (fr_, st, dur) in COND.items():
        try:
            s2 = call(snd, "Change gender", 75, 600, fr_, med * 2 ** (st / 12) if st else 0.0, 1.0, dur)
            out[name] = logmel(s2.values[0].astype(np.float32))
        except Exception:
            out[name] = None
    return i, out


def run(M, fold, use, n_per_group=40, seed=0):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rng = np.random.default_rng(seed)
    y = M.y.values
    L = [CL.prep(x) for x in np.load("logmel.npy", allow_pickle=True)]
    nets = []
    for f in range(5):
        n = CL.Net()
        n.load_state_dict(torch.load(f"cnn_fold{f}.pt", map_location="cpu"))
        nets.append(n.eval())

    def fix(x):
        if len(x) >= CL.CROP:
            return x
        return np.pad(x, ((0, CL.CROP - len(x)), (0, 0)))

    idx = np.where(use)[0]
    feats = {k: [] for k in ["input log-mel stats", "block 1", "block 2", "block 3", "block 4", "final embedding"]}
    logit = np.zeros(len(M))
    with torch.no_grad():
        for i in idx:
            x = torch.tensor(fix(L[i])[:800])[None]
            net = nets[fold[i]]
            blocks = CL.block_features(net, x)
            e = net.embed(x)
            logit[i] = net.out(e).item()
            feats["input log-mel stats"].append(np.r_[L[i].mean(0), L[i].std(0)])
            for b in range(4):
                feats[f"block {b + 1}"].append(blocks[b][0].numpy())
            feats["final embedding"].append(e[0].numpy())
    groups = M.speaker.values[idx]
    probe = []
    for layer, Fz in feats.items():
        Fz = np.array(Fz)
        Fz = (Fz - Fz.mean(0)) / (Fz.std(0) + 1e-6)
        for t in TARGETS:
            tv = M[t].values[idx]
            ok = np.isfinite(tv)
            pred = np.full(ok.sum(), np.nan)
            for a, b in GroupKFold(5).split(Fz[ok], tv[ok], groups[ok]):
                pred[b] = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Fz[ok][a], tv[ok][a]).predict(Fz[ok][b])
            probe.append(dict(layer=layer, target=t, R2=r2_score(tv[ok], pred)))
    P = pd.DataFrame(probe).pivot(index="layer", columns="target", values="R2").loc[list(feats)]
    print("=== A. Linear-probe R^2 (held-out speakers) of each physical quantity, by layer ===")
    print(P.round(3).to_string())

    E = np.array(feats["final embedding"])
    yy = y[idx]
    W = torch.stack([n.out.weight[0].detach() for n in nets]).numpy()
    bvec = np.array([n.out.bias.item() for n in nets])
    fi = fold[idx]
    def auc_after(D):
        Q = np.linalg.qr(D.T)[0] if len(D) else np.zeros((64, 0))
        Ep = E - (E @ Q) @ Q.T
        s = (Ep * W[fi]).sum(1) + bvec[fi]
        return roc_auc_score(yy, s)
    dirs = {}
    for t in ["log_f0", "log_vtl", "artic_rate"]:
        tv = M[t].values[idx]
        ok = np.isfinite(tv)
        d = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(E[ok], tv[ok]).coef_
        dirs[t] = d / np.linalg.norm(d)
    base = auc_after(np.zeros((0, 64)))
    rand = [auc_after(rng.standard_normal((1, 64))) for _ in range(50)]
    rand3 = [auc_after(rng.standard_normal((3, 64))) for _ in range(50)]
    print(f"\n=== C. Utterance AUC after removing directions from the final embedding (baseline {base:.3f}) ===")
    for t, d in dirs.items():
        print(f"  remove {t:<11} direction: {auc_after(d[None]):.3f}")
    print(f"  remove all three physics directions: {auc_after(np.stack(list(dirs.values()))):.3f}")
    print(f"  remove 1 random direction: {np.mean(rand):.3f} (5th pct {np.percentile(rand, 5):.3f});  3 random: {np.mean(rand3):.3f} (5th pct {np.percentile(rand3, 5):.3f})")
    print(f"  share of the age head aligned with the physics subspace: "
          f"{np.linalg.norm(np.linalg.qr(np.stack(list(dirs.values())).T)[0].T @ W.mean(0)) / np.linalg.norm(W.mean(0)):.2f} (random 3-D subspace: ~{np.sqrt(3 / 64):.2f})")

    pick = []
    for f in range(5):
        for g in (0, 1):
            c = np.where((fold == f) & use & (y == g))[0]
            pick += list(rng.choice(c, min(n_per_group, len(c)), replace=False))
    with Pool(max(1, os.cpu_count() or 1)) as pool:
        res = pool.map(manipulate, [(i, M.path[i]) for i in pick], chunksize=4)
    rows = []
    with torch.no_grad():
        for i, out in res:
            if out["null resynthesis"] is None:
                continue
            net = nets[fold[i]]
            sc = {k: net(torch.tensor(fix(CL.prep(v))[:800])[None]).item() for k, v in out.items() if v is not None}
            for k in sc:
                if k != "null resynthesis":
                    rows.append(dict(utt=i, spk=M.speaker[i], group="adult" if y[i] else "child", condition=k, delta=sc[k] - sc["null resynthesis"]))
    D = pd.DataFrame(rows)
    def ci(v):
        b = [np.mean(rng.choice(v, len(v))) for _ in range(1000)]
        return np.percentile(b, [2.5, 97.5])
    out = []
    for cnd, g in D.groupby("condition"):
        lo, hi = ci(g.delta.values)
        out.append(dict(condition=cnd, physics_predicts=PRED[cnd], mean_delta_logit=g.delta.mean(), ci_low=lo, ci_high=hi,
                        children=g[g.group == "child"].delta.mean(), adults=g[g.group == "adult"].delta.mean(),
                        agrees=(np.sign(g.delta.mean()) == (1 if PRED[cnd] == "+" else -1)) and (lo > 0 or hi < 0)))
    B = pd.DataFrame(out).set_index("condition").loc[list(PRED)]
    print("\n=== B. Causal effect of one physical factor on the adult logit (edited minus null-resynthesised, held-out models) ===")
    print(B.round(3).to_string())
    P.to_csv("mi_probes.csv")
    B.to_csv("mi_interventions.csv")
    return P, B, dict(base=base, dirs={t: auc_after(d[None]) for t, d in dirs.items()}, all3=auc_after(np.stack(list(dirs.values()))), rand=rand, rand3=rand3)
