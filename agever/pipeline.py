import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import shap
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from transformers import AutoFeatureExtractor, WavLMModel

import cnn_lib as CL
import extra as SX
import feats
import mechinterp as MI
import models as SM
import privacy as SP
import transfer as TR


SO762_URL = "https://github.com/jimbozhang/speechocean762"


def get_data():
    if not os.path.exists("so762"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", SO762_URL, "so762_repo"], check=True)
        os.symlink(os.path.abspath("so762_repo"), "so762")


def features():
    if not os.path.exists("meta_physics.csv"):
        feats.run_extraction()


def cnn():
    if os.path.exists("cnn_oof.npz") and all(os.path.exists(f"cnn_fold{f}.pt") for f in range(5)):
        return
    M = SM.load_meta()
    fold = SM.folds(M)
    y = M.y.values
    bad, _ = SM.audit_labels(M)
    use = M.group.isin(["<13", "18+"]).values & ~M.speaker.isin(bad).values
    L = [CL.prep(x) for x in np.load("logmel.npy", allow_pickle=True)]
    oof, emb, trstd = np.zeros(len(M)), np.zeros((len(M), 64), np.float32), np.zeros(5)
    for f in range(5):
        te = np.where(fold == f)[0]
        trix = np.where((fold != f) & use)[0]
        oof[te], emb[te], trstd[f], net = CL.train_cnn(L, y, trix, te, seed=f, return_net=True)
        torch.save(net.state_dict(), f"cnn_fold{f}.pt")
        print(f"fold {f}: utterance AUC {roc_auc_score(y[te][use[te]], oof[te][use[te]]):.3f}", flush=True)
    np.savez("cnn_oof.npz", oof=oof, emb=emb, trstd=trstd, fold=fold)


def wavlm():
    if os.path.exists("wavlm.npy"):
        return np.load("wavlm.npy")
    M = SM.load_meta()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to(dev)
    WV = np.zeros((len(M), 13, 768), np.float16)
    with torch.no_grad():
        for i, p in enumerate(M.path):
            y, sr = sf.read(p, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            if sr != 16000:
                y = resample_poly(y, 16000, sr).astype(np.float32)
            hs = wm(**fe(y[:160000], sampling_rate=16000, return_tensors="pt").to(dev), output_hidden_states=True).hidden_states
            WV[i] = torch.stack([h[0].mean(0) for h in hs]).float().cpu().numpy()
            if i % 500 == 0:
                print(i, "/", len(M), flush=True)
    np.save("wavlm.npy", WV)
    return WV


def spk_auc(M, T, u):
    s = pd.DataFrame({"s": M.speaker[u], "T": T[u], "y": M.y.values[u]}).groupby("s").mean()
    return roc_auc_score(s.y, s["T"])


def sequential(M, fold, WV, use):
    y = M.y.values
    Xraw = M[SM.FEATS].values.astype(float)
    WVf = WV.astype(np.float32)
    seq = dict(logit=np.zeros(len(M)), emb=WVf.mean(1), physics=True, deep=True, extra={})
    for f in range(5):
        tr, te = fold != f, fold == f
        trm = tr & use
        mu, sd = np.nanmean(Xraw[tr], 0), np.nanstd(Xraw[tr], 0) + 1e-9
        Ct = (Xraw - mu) / sd
        m = SM.fit_wavlm(WVf[trm], y[trm], Ct[trm], "cbm_seq", seed=f)
        with torch.no_grad():
            lo, cp, contrib = m(torch.tensor(WVf[te]))
        seq["logit"][te] = lo.numpy()
        seq["extra"][f] = dict(concepts=cp.numpy(), contrib=contrib.numpy(), praat=Ct[te])
    return seq


def fidelity(R, names, F_):
    out = {}
    for n in names:
        ex = R[n]["extra"]
        cp, pr = np.concatenate([ex[f]["concepts"] for f in range(5)]), np.concatenate([ex[f]["praat"] for f in range(5)])
        out[n] = pd.Series({k: np.corrcoef(cp[np.isfinite(pr[:, j]), j], pr[np.isfinite(pr[:, j]), j])[0, 1] for j, k in enumerate(F_)})
    return pd.DataFrame(out)


def shap_shares(R, F_):
    nam = pd.Series(np.abs(np.concatenate([R["physics NAM (monotone)"]["extra"][f] for f in range(5)])).mean(0), index=F_)
    ts = [shap.TreeExplainer(R["physics + XGBoost"]["extra"][f][0]).shap_values(R["physics + XGBoost"]["extra"][f][1]) for f in range(5)]
    tab = {"physics NAM (exact SHAP)": nam, "physics XGBoost (TreeSHAP)": pd.Series(np.abs(np.concatenate(ts)).mean(0), index=F_)}
    ex = R["WavLM physics concept bottleneck"]["extra"]
    con = np.concatenate([ex[f]["contrib"] for f in range(5)])
    tab["WavLM concept bottleneck (exact SHAP)"] = pd.Series(np.abs(con - con.mean(0)).mean(0), index=F_)
    imp = pd.DataFrame(tab)
    return imp / imp.sum()


def transfer_run(M, keep, WV, R, cmu_dir, libri_dir):
    D = TR.collect(cmu_dir, libri_dir, per_speaker=10)
    E = TR.featurize(D)
    TT, OUT = TR.evaluate(M, keep, E, WV)
    ye = E.y.values
    spk = E.speaker.values
    u = M.group.isin(["<13", "18+"]).values & keep
    sd_w = R["WavLM probe (pretrained)"]["logit"][u].std()
    sd_p = R["physics + XGBoost"]["logit"][u].std()
    cands = {"WavLM probe": OUT["WavLM probe"], "physics + XGBoost": OUT["physics + XGBoost"],
             "WavLM + physics (training-data scaling only)": OUT["WavLM probe"] / sd_w + OUT["physics + XGBoost"] / sd_p}
    rows = []
    for n, T in cands.items():
        s = pd.DataFrame({"s": spk, "T": T, "y": ye}).groupby("s").mean()
        rows.append({"model": n, "children accepted utt %": 100 * (T[ye == 0] > 0).mean(), "children accepted spk %": 100 * (s["T"][s.y == 0] > 0).mean(),
                     "adults accepted utt %": 100 * (T[ye == 1] > 0).mean(), "adults accepted spk %": 100 * (s["T"][s.y == 1] > 0).mean(), "utt AUC": roc_auc_score(ye, T)})
    names = {"physics + XGBoost": "physics + XGBoost", "physics NAM (monotone)": "physics NAM (monotone)", "CNN on log-mel": "CNN on log-mel (from scratch)",
             "WavLM probe": "WavLM probe (pretrained)", "WavLM sequential concept bottleneck": "WavLM sequential concept bottleneck"}
    tr_ = TT.set_index("model").speaker_AUC
    drop = pd.Series({k: spk_auc(M, R[v]["logit"], u) - tr_[k] for k, v in names.items() if v in R and k in tr_}, name="in-domain minus transfer speaker AUC")
    n_sp = D.groupby("corpus").speaker.nunique().to_dict()
    return TT, pd.DataFrame(rows), drop, n_sp


def main(cmu_dir=None, libri_dir=None, out="results", fuse_cnn=True, mech=True):
    os.makedirs(out, exist_ok=True)

    def w(name):
        return os.path.join(out, name)

    get_data()
    features()
    cnn()
    M = SM.load_meta()
    fold = SM.folds(M)
    LM = np.load("logmel.npy", allow_pickle=True)
    bad, flagged = SM.audit_labels(M)
    keep = ~M.speaker.isin(bad).values
    flagged.round(1).to_csv(w("label_audit_flagged.csv"))
    cz = np.load("cnn_oof.npz")
    WV = wavlm()
    R = SM.run_grid(M, fold, LM=LM, WV=WV, cnn_oof=cz, train_mask=keep, fuse_cnn=fuse_cnn)
    use = M.group.isin(["<13", "18+"]).values & keep
    R["WavLM sequential concept bottleneck"] = sequential(M, fold, WV, use)
    T = SP.analyse(M, fold, R, keep=keep)
    T_all = SP.analyse(M, fold, R)
    T.to_csv(w("grid_audited.csv"), index=False)
    T_all.to_csv(w("grid_all_labels.csv"), index=False)
    FID = fidelity(R, ["WavLM physics concept bottleneck", "WavLM sequential concept bottleneck"], SM.FEATS)
    FID.to_csv(w("concept_fidelity.csv"))
    shap_shares(R, SM.FEATS).to_csv(w("shap_shares.csv"))
    BM = SX.benchmarks(M, R, keep, B=1000)
    BM.to_csv(w("benchmarks_ci.csv"), index=False)
    SUB = {k: R[k] for k in ("physics + XGBoost", "CNN on log-mel (from scratch)", "WavLM probe (pretrained)", "WavLM + physics (stacked)") if k in R}
    COMP = SX.composition(M, fold, SUB, keep)
    COMP.to_csv(w("composition.csv"), index=False)
    if mech:
        P, B, C = MI.run(M, fold, use=use, n_per_group=40)
        P.to_csv(w("mi_probes.csv"))
        B.to_csv(w("mi_interventions.csv"))
        json.dump({k: (v if not isinstance(v, (list, np.ndarray)) else list(map(float, v))) for k, v in C.items()}, open(w("mi_ablation.json"), "w"), default=float, indent=1)
    if cmu_dir and libri_dir:
        TT, FAIR, DROP, n_sp = transfer_run(M, keep, WV, R, cmu_dir, libri_dir)
        TT.to_csv(w("transfer.csv"), index=False)
        FAIR.to_csv(w("transfer_fair_scaling.csv"), index=False)
        DROP.to_csv(w("transfer_auc_drop.csv"))
        json.dump(n_sp, open(w("transfer_speakers.json"), "w"))
    print(T[["model", "speaker_AUC", "utt_AUC", "decision bacc K=8", "ID% release C=2"]].sort_values("speaker_AUC", ascending=False).round(3).to_string(index=False))
    return R, T


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else None, a[1] if len(a) > 1 else None)
