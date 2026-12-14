
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import privacy as SP


def _boot(fn, spk, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(spk)
    idx = {s: np.where(spk == s)[0] for s in u}
    vals = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        ix = np.concatenate([idx[s] for s in pick])
        try:
            vals.append(fn(ix))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def benchmarks(M, models, keep, B=1000):
    spk = M.speaker.values
    base = M.group.isin(["<13", "18+"]).values & keep
    hard = keep & (((M.age >= 11) & (M.age <= 12)) | ((M.age >= 18) & (M.gender == "f"))).values
    teen = keep & ((M.age >= 13) & (M.age <= 15) | (M.age >= 18)).values
    rows = []
    for name, m in models.items():
        T = m["logit"]
        def spk_auc(mask):
            def f(ix):
                d = pd.DataFrame({"s": spk[ix], "T": T[ix], "y": (M.age.values[ix] >= 18).astype(int)}).groupby("s").mean()
                return roc_auc_score(d.y, d["T"])
            ix = np.where(mask)[0]
            est = f(ix)
            lo, hi = _boot(lambda j: f(ix[j]), spk[ix], B)
            return est, lo, hi
        def utt_bacc(mask):
            ix = np.where(mask)[0]
            yy = (M.age.values >= 18).astype(int)

            def f(j):
                return balanced_accuracy_score(yy[ix][j], T[ix][j] > 0)

            est = f(np.arange(len(ix)))
            lo, hi = _boot(f, spk[ix], B)
            return est, lo, hi
        r = {"model": name}
        for lab, fn, mask in (("speaker AUC <13 vs adult", spk_auc, base), ("1-utterance decision bacc", utt_bacc, base),
                              ("speaker AUC 11-12 vs adult women", spk_auc, hard), ("speaker AUC 13-15 vs adult", spk_auc, teen)):
            e, lo, hi = fn(mask)
            r[lab] = f"{e:.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def composition(M, fold, models, keep, C=2.0, K=2, max_sessions=5, seed=0):
    rng = np.random.default_rng(seed)
    use = M.group.isin(["<13", "18+"]).values & keep
    rows = []
    sig = SP.sigma_for(C)
    for name, m in models.items():
        T = m["logit"]
        for f in range(5):
            te = (fold == f) & use
            d = pd.DataFrame({"spk": M.speaker.values[te], "sess": M.k.values[te] // K, "T": T[te]}).groupby(["spk", "sess"]).T.mean().reset_index()
            sd = d["T"].std()
            for enc in ("score release", "decision release"):
                u = np.tanh(d["T"].values / sd) if enc == "score release" else np.sign(d["T"].values)
                d["r"] = u + sig * rng.standard_normal(len(d))
                for n in range(1, max_sessions + 1):
                    en = d[d.sess < n]
                    pr = d[(d.sess >= n) & (d.sess < 2 * n)]
                    if pr.spk.nunique() < 10:
                        continue
                    ce, cp = en.groupby("spk").r.mean(), pr.groupby("spk").r.mean()
                    common = ce.index.intersection(cp.index)
                    pred = common[np.abs(cp[common].values[:, None] - ce[common].values[None]).argmin(1)]
                    rows.append(dict(model=name, encoding=enc, n_releases=n, fold=f, top1=float((pred == common).mean()), N=len(common)))
    R_ = pd.DataFrame(rows).groupby(["model", "encoding", "n_releases"]).agg(top1=("top1", "mean"), N=("N", "mean")).reset_index()
    R_["chance"] = 1 / R_.N
    return R_
