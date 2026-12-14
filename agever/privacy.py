import math

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def sigma_for(C):
    return 1 / math.sqrt(2 ** (2 * C) - 1)


def fano(C, N):
    return min(1.0, (C + 1) / math.log2(N))


def theory(a, C):
    s = sigma_for(C)
    return a * norm.cdf(1 / s) + (1 - a) * (1 - norm.cdf(1 / s))


def id_top1(R, spk, sess):
    R = np.asarray(R, float).reshape(len(R), -1)
    en, pr = sess % 2 == 0, sess % 2 == 1
    cls = np.unique(spk[en])
    pr = pr & np.isin(spk, cls)
    if R.shape[1] > 1:
        R = np.nan_to_num((R - np.nanmean(R[en], 0)) / (np.nanstd(R[en], 0) + 1e-9))
        if R.shape[1] > 40:
            R = PCA(40, random_state=0).fit(R[en]).transform(R)
        lda = LinearDiscriminantAnalysis(n_components=min(len(cls) - 1, R.shape[1])).fit(R[en], spk[en])
        Ze, Zp = lda.transform(R[en]), lda.transform(R[pr])
    else:
        Ze, Zp = R[en], R[pr]
    cen = np.stack([Ze[spk[en] == c].mean(0) for c in cls])
    pred = cls[((Zp[:, None] - cen[None]) ** 2).sum(-1).argmin(1)]
    return float((pred == spk[pr]).mean()), len(cls)


def analyse(M, fold, models, caps=(0.5, 1, 2), Ks=(1, 8), seed=0, keep=None):
    rng = np.random.default_rng(seed)
    use = M.group.isin(["<13", "18+"]).values
    if keep is not None:
        use = use & keep
    y = M.y.values
    spk = M.speaker.values
    kk = M.k.values
    rows = []
    for name, m in models.items():
        T = m["logit"]
        r = dict(model=name, physics=m["physics"], deep=m["deep"], utt_AUC=roc_auc_score(y[use], T[use]))
        sp_ = pd.DataFrame({"s": spk[use], "T": T[use], "y": y[use]}).groupby("s").mean()
        r["speaker_AUC"] = roc_auc_score(sp_.y, sp_["T"])
        ids = []
        for f in range(5):
            te = fold == f
            if m["emb"] is not None:
                ids.append(id_top1(m["emb"][te], spk[te], kk[te])[0])
        r["ID% full representation"] = 100 * np.mean(ids) if ids else np.nan
        r["ID% raw score"] = 100 * np.mean([id_top1(T[fold == f], spk[fold == f], kk[fold == f])[0] for f in range(5)])
        for K in Ks:
            df = pd.DataFrame({"spk": spk, "sess": kk // K, "T": T, "y": y, "use": use, "f": fold})
            d = df.groupby(["spk", "sess"]).agg(T=("T", "mean"), y=("y", "first"), use=("use", "first"), f=("f", "first"), n=("T", "size")).reset_index()
            d = d[d.n == K]
            mm = d.use.values
            a = balanced_accuracy_score(d.y[mm], d["T"].values[mm] > 0)
            r[f"decision bacc K={K}"] = a
            for C in caps:
                Rl = np.sign(d["T"].values) + sigma_for(C) * rng.standard_normal(len(d))
                r[f"bacc K={K} C={C:g}"] = balanced_accuracy_score(d.y[mm], Rl[mm] > 0)
                r[f"theory K={K} C={C:g}"] = theory(a, C)
                if K == max(Ks):
                    tops = [id_top1(Rl[d.f.values == f], d.spk.values[d.f.values == f], d.sess.values[d.f.values == f]) for f in range(5)]
                    r[f"ID% release C={C:g}"] = 100 * np.mean([t[0] for t in tops])
                    r["N"] = np.mean([t[1] for t in tops])
        rows.append(r)
    T = pd.DataFrame(rows)
    T["chance %"] = 100 / T.N
    for C in caps:
        T[f"Fano % C={C:g}"] = 100 * fano(C, T.N.mean())
    return T
