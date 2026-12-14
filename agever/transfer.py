import glob
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import xgboost as xgb
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from transformers import AutoFeatureExtractor, WavLMModel

import cnn_lib as CL
import feats
import models as SM


TRANSFER_FEATS = ["log_vtl", "log_f0", "f0_range_st", "log_f2_f1", "log_f3_f2", "hnr", "jitter", "shimmer", "tilt_db_oct"]
TRANSFER_MONO = {"log_vtl": +1, "log_f0": -1}


def read_audio(path, max_s=10):
    try:
        y, sr = sf.read(path, dtype="float32")
    except Exception:
        raw = open(path, "rb").read()
        hdr = raw[:1024].decode("latin-1")
        kv = {}
        for line in hdr.splitlines():
            p = line.split()
            if len(p) >= 3:
                kv[p[0]] = p[2]
        n_hdr = int(hdr.splitlines()[1]) if hdr.splitlines()[1].strip().isdigit() else 1024
        if "shorten" in kv.get("sample_coding", ""):
            raise RuntimeError(path + " is shorten-compressed SPHERE; convert to WAV first")
        sr = int(kv.get("sample_rate", 16000))
        order = "<" if kv.get("sample_byte_format", "01") == "01" else ">"
        y = np.frombuffer(raw[n_hdr:], dtype=order + "i2").astype(np.float32) / 32768.0
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        y = resample_poly(y, 16000, sr).astype(np.float32)
    return y[: max_s * 16000]


def collect(cmu_dir, libri_dir, per_speaker=10, seed=0):
    rows = []
    for p in sorted(glob.glob(os.path.join(cmu_dir, "**", "*.sph"), recursive=True) + glob.glob(os.path.join(cmu_dir, "**", "*.wav"), recursive=True)):
        parts = p.split(os.sep)
        spk = parts[parts.index("signal") - 1] if "signal" in parts else os.path.basename(os.path.dirname(p))
        rows.append(dict(path=p, speaker="cmu_" + spk, corpus="CMU Kids", y=0))
    for p in sorted(glob.glob(os.path.join(libri_dir, "**", "*.flac"), recursive=True)):
        parts = os.path.relpath(p, libri_dir).split(os.sep)
        spk = next((x for x in parts if x.isdigit()), parts[0])
        rows.append(dict(path=p, speaker="ls_" + spk, corpus="LibriSpeech", y=1))
    D = pd.DataFrame(rows)
    return D.sample(frac=1, random_state=seed).groupby("speaker").head(per_speaker).sort_values(["corpus", "speaker"]).reset_index(drop=True)


def featurize(D, cache="transfer_feats.pkl"):
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to(dev)
    phys, lms, wv = [], [], []
    for i, p in enumerate(D.path):
        y = read_audio(p)
        sf.write("_tmp.wav", y, 16000)
        out, LM = feats.measure(("_tmp.wav", ""))
        phys.append(out)
        lms.append(LM)
        with torch.no_grad():
            hs = wm(**fe(y, sampling_rate=16000, return_tensors="pt").to(dev), output_hidden_states=True).hidden_states
            wv.append(torch.stack([h[0].mean(0) for h in hs]).float().cpu().numpy().astype(np.float16))
        if i % 200 == 0:
            print(i, "/", len(D), flush=True)
    E = pd.concat([D.reset_index(drop=True), pd.DataFrame(phys)], axis=1)
    E["logmel"] = lms
    E["wavlm"] = wv
    E.to_pickle(cache)
    return E


def evaluate(M, keep, E, WV, cnn_epochs=8):
    use = M.group.isin(["<13", "18+"]).values & keep
    y = M.y.values
    ye = E.y.values
    out = {}
    Xs, Xe = M[TRANSFER_FEATS].values.astype(float), E[TRANSFER_FEATS].values.astype(float)
    mu, sd = np.nanmean(Xs[use], 0), np.nanstd(Xs[use], 0) + 1e-9
    Zs, Ze = np.nan_to_num((Xs - mu) / sd), np.nan_to_num((Xe - mu) / sd)
    spw = (1 - y[use].mean()) / y[use].mean()
    out["physics + XGBoost"] = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, scale_pos_weight=spw).fit(Zs[use], y[use]).predict(Ze, output_margin=True)
    old = SM.FEATS
    try:
        SM.FEATS = TRANSFER_FEATS
        nam = SM.fit_nam(Zs[use], y[use], mono=TRANSFER_MONO)
        with torch.no_grad():
            out["physics NAM (monotone)"] = nam(torch.tensor(Ze, dtype=torch.float32)).numpy()
    finally:
        SM.FEATS = old
    Ls = [CL.prep(x) for x in np.load("logmel.npy", allow_pickle=True)]
    Le = [CL.prep(x) for x in E.logmel]
    out["CNN on log-mel"] = CL.train_cnn(Ls + Le, np.r_[y, ye], np.where(use)[0], np.arange(len(Ls), len(Ls) + len(Le)), epochs=cnn_epochs)[0]
    We, Ws = np.stack(E.wavlm.values).astype(np.float32), WV.astype(np.float32)
    Cs = (M[SM.FEATS].values.astype(float) - np.nanmean(M[SM.FEATS].values[use], 0)) / (np.nanstd(M[SM.FEATS].values[use], 0) + 1e-9)
    pr = SM.fit_wavlm(Ws[use], y[use], Cs[use], "probe")
    sq = SM.fit_wavlm(Ws[use], y[use], Cs[use], "cbm_seq")
    with torch.no_grad():
        out["WavLM probe"] = pr(torch.tensor(We))[0].numpy()
        out["WavLM sequential concept bottleneck"] = sq(torch.tensor(We))[0].numpy()

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)

    out["WavLM probe + physics (equal-weight)"] = z(out["WavLM probe"]) + z(out["physics + XGBoost"])
    rows = []
    for k, T in out.items():
        s = pd.DataFrame({"s": E.speaker, "T": T, "y": ye}).groupby("s").mean()
        rows.append(dict(model=k, utt_AUC=roc_auc_score(ye, T), speaker_AUC=roc_auc_score(s.y, s["T"]),
                         **{"children accepted as adult %": 100 * (T[ye == 0] > 0).mean(), "adults accepted %": 100 * (T[ye == 1] > 0).mean()}))
    return pd.DataFrame(rows).sort_values("speaker_AUC", ascending=False), out
