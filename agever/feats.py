import math
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.signal import resample_poly, welch


ROOT = "so762"
SR = 16000


def readkv(p):
    d = {}
    for l in open(p):
        k, *v = l.strip().split(maxsplit=1)
        d[k] = v[0] if v else ""
    return d


FEATS = ["log_vtl", "log_f0", "f0_range_st", "log_f2_f1", "log_f3_f2", "hnr", "jitter", "shimmer", "tilt_db_oct", "artic_rate", "pause_frac"]


def build_meta():
    rows = []
    for part in ("train", "test"):
        wav = readkv(f"{ROOT}/{part}/wav.scp")
        txt = readkv(f"{ROOT}/{part}/text")
        age = readkv(f"{ROOT}/{part}/spk2age")
        gen = readkv(f"{ROOT}/{part}/spk2gender")
        u2s = readkv(f"{ROOT}/{part}/utt2spk")
        for u, p in wav.items():
            s = u2s[u]
            rows.append(dict(utt=u, speaker=s, age=int(age[s]), gender=gen[s], text=txt[u], path=f"{ROOT}/{p}"))
    return pd.DataFrame(rows).sort_values("utt").reset_index(drop=True)


def syllables(text):
    return sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in re.findall(r"[A-Za-z']+", text))


def measure(args):
    path, text = args
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = resample_poly(y, SR, sr).astype(np.float32)
    out = dict.fromkeys(FEATS, np.nan)
    snd = parselmouth.Sound(y.astype(np.float64), SR)
    p = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=600.0)
    f0, t = p.selected_array["frequency"], p.xs()
    v = f0 > 0
    nfft, hop, win = 512, 160, 400
    nfr = 1 + max(0, (len(y) - win) // hop)
    idx = np.arange(win)[None] + hop * np.arange(nfr)[:, None]
    P = np.abs(np.fft.rfft(y[idx] * np.hanning(win), nfft))**2
    lo, hi = 2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 7800 / 700)
    pts = 700 * (10**(np.linspace(lo, hi, 66) / 2595) - 1)
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    fb = np.stack([np.clip(np.minimum((fr - pts[i]) / (pts[i + 1] - pts[i]), (pts[i + 2] - fr) / (pts[i + 2] - pts[i + 1])), 0, None) for i in range(64)])
    LM = np.log(P @ fb.T + 1e-8).astype(np.float16)
    if v.sum() < 10:
        return out, LM
    med = float(np.median(f0[v]))
    out["log_f0"] = math.log(med)
    out["f0_range_st"] = float(12 * np.log2(np.percentile(f0[v], 90) / np.percentile(f0[v], 10)))
    ceiling = 5000.0 if med < 160 else (5500.0 if med < 250 else 6500.0)
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=ceiling)
    tv = t[v][::2]
    Fm = np.array([[fm.get_value_at_time(i, x) for x in tv] for i in (1, 2, 3, 4)])
    ok = np.isfinite(Fm).all(0)
    if ok.sum() >= 5:
        Fq = np.median(Fm[:, ok], 1)
        if np.all(np.diff(Fq) > 0):
            x = (2 * np.arange(1, 5) - 1) / 2.0
            dF = float((Fq * x).sum() / (x * x).sum())
            out["log_vtl"] = math.log(35000.0 / (2 * dF))
            out["log_f2_f1"], out["log_f3_f2"] = math.log(Fq[1] / Fq[0]), math.log(Fq[2] / Fq[1])
    h = snd.to_harmonicity_cc()
    hv = h.values[h.values > -200]
    out["hnr"] = float(hv.mean()) if hv.size else np.nan
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 60, 600)
        out["jitter"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        pass
    fw, Pw = welch(y, SR, nperseg=1024)
    band = (fw >= 100) & (fw <= 4000)
    out["tilt_db_oct"] = float(np.polyfit(np.log2(fw[band]), 10 * np.log10(Pw[band] + 1e-20), 1)[0])
    iv = snd.to_intensity(time_step=0.01).values[0]
    sdur = (iv > iv.max() - 25).sum() * 0.01
    if sdur > 0.3:
        out["artic_rate"] = syllables(text) / sdur
        out["pause_frac"] = 1 - sdur / (len(y) / SR)
    return out, LM


def run_extraction():
    META = build_meta()
    with Pool(os.cpu_count()) as pool:
        res = pool.map(measure, list(zip(META.path, META.text)), chunksize=20)
    PH = pd.DataFrame([r[0] for r in res])
    M = pd.concat([META, PH], axis=1)
    M.to_csv("meta_physics.csv", index=False)
    np.save("logmel.npy", np.array([r[1] for r in res], dtype=object), allow_pickle=True)
    print("done", len(M))
    print(M.groupby(np.where(M.age <= 12, "<13", np.where(M.age >= 18, "18+", "13-17")))[FEATS].median().round(3).T)
