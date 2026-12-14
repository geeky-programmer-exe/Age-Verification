
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import StratifiedKFold as SKF
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cnn_lib as CL


FEATS = ["log_vtl","log_f0","f0_range_st","log_f2_f1","log_f3_f2","hnr","jitter","shimmer","tilt_db_oct","artic_rate","pause_frac"]
MONO = {"log_vtl": +1, "log_f0": -1, "artic_rate": +1}


def load_meta(path="meta_physics.csv"):
    M = pd.read_csv(path, dtype={"speaker": str, "utt": str})
    M["group"] = np.where(M.age <= 12, "<13", np.where(M.age >= 18, "18+", "13-17"))
    M["y"] = (M.group == "18+").astype(int)
    M["k"] = M.groupby("speaker").cumcount()
    return M


def folds(M):
    spk = M.drop_duplicates("speaker")[["speaker", "group"]].reset_index(drop=True)
    out = np.zeros(len(M), int)
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(spk.speaker, spk.group)):
        out[M.speaker.isin(spk.speaker[b]).values] = f
    return out


def mfcc_stats(LM):
    out = []
    for x in LM:
        x = np.asarray(x, np.float32)
        c = dct(x, type=2, norm="ortho", axis=1)[:, :20]
        d = np.diff(c, axis=0)
        out.append(np.r_[c.mean(0), c.std(0), d.mean(0), d.std(0)])
    return np.array(out)


class FeatureNet(nn.Module):
    def __init__(self, sign=0, h=32):
        super().__init__()
        self.sign = sign
        self.w1, self.b1 = nn.Parameter(torch.randn(1, h) * .5), nn.Parameter(torch.zeros(h))
        self.w2, self.b2 = nn.Parameter(torch.randn(h, h) * .2), nn.Parameter(torch.zeros(h))
        self.w3 = nn.Parameter(torch.randn(h, 1) * .2)

    def forward(self, x):
        if self.sign:
            h = torch.tanh(x @ F.softplus(self.w1) + self.b1)
            h = torch.tanh(h @ F.softplus(self.w2) + self.b2)
            return self.sign * (h @ F.softplus(self.w3))
        h = F.gelu(x @ self.w1 + self.b1)
        h = F.gelu(h @ self.w2 + self.b2)
        return h @ self.w3


class NAM(nn.Module):
    def __init__(self, mono):
        super().__init__()
        self.nets = nn.ModuleList([FeatureNet(mono.get(f, 0)) for f in FEATS])
        self.bias = nn.Parameter(torch.zeros(1))

    def contributions(self, X):
        return torch.cat([n(X[:, i:i+1]) for i, n in enumerate(self.nets)], 1)

    def forward(self, X):
        return self.contributions(X).sum(1) + self.bias


def _balanced_w(y):
    y = torch.as_tensor(y, dtype=torch.float32)
    return torch.where(y > .5, .5 / y.mean(), .5 / (1 - y.mean()))


def fit_nam(X, y, mono=MONO, epochs=200, seed=0, l2=1e-2):
    torch.manual_seed(seed)
    m = NAM(mono)
    opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    w = _balanced_w(y)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 256):
            ix = perm[b:b+256]
            c = m.contributions(Xt[ix])
            loss = (F.binary_cross_entropy_with_logits(c.sum(1) + m.bias, yt[ix], reduction="none") * w[ix]).mean() + l2 * (c ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        m.centers = m.contributions(Xt).mean(0)
    return m


class WavLMHead(nn.Module):
    def __init__(self, kind, D=768, L=13):
        super().__init__()
        self.kind = kind
        self.ln, self.lw = nn.LayerNorm(D), nn.Parameter(torch.zeros(L))
        self.enc = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 128), nn.GELU(), nn.Dropout(.1))
        if kind == "probe":
            self.out = nn.Linear(128, 1)
        else:
            self.concept = nn.Linear(128, len(FEATS))
            self.nam = NAM(MONO)

    def embed(self, x):
        return self.enc((torch.softmax(self.lw, 0)[None, :, None] * self.ln(x)).sum(1))

    def forward(self, x):
        h = self.embed(x)
        if self.kind == "probe":
            return self.out(h).squeeze(1), None, None
        c = self.concept(h)
        contrib = self.nam.contributions(c)
        return contrib.sum(1) + self.nam.bias, c, contrib


def fit_wavlm_sequential(Xw, y, C, epochs=30, seed=0):
    torch.manual_seed(seed)
    m = WavLMHead("cbm", Xw.shape[2], Xw.shape[1])
    Xt, yt, Ct = torch.tensor(Xw, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)
    p1 = [p for n, p in m.named_parameters() if not n.startswith("nam.")]
    opt = torch.optim.AdamW(p1, 1e-3, weight_decay=1e-3)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 128):
            ix = perm[b:b+128]
            c = m.concept(m.embed(Xt[ix]))
            ok = torch.isfinite(Ct[ix])
            loss = F.mse_loss(c[ok], Ct[ix][ok])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        Cp = m.concept(m.embed(Xt))
    for p in p1:
        p.requires_grad_(False)
    opt = torch.optim.AdamW(m.nam.parameters(), 3e-3, weight_decay=1e-4)
    w = _balanced_w(y)
    for ep in range(epochs * 3):
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 256):
            ix = perm[b:b+256]
            contrib = m.nam.contributions(Cp[ix])
            loss = (F.binary_cross_entropy_with_logits(contrib.sum(1) + m.nam.bias, yt[ix], reduction="none") * w[ix]).mean() + 1e-2 * (contrib ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def fit_wavlm(Xw, y, C, kind, epochs=30, seed=0):
    if kind == "cbm_seq":
        return fit_wavlm_sequential(Xw, y, C, epochs, seed)
    torch.manual_seed(seed)
    m = WavLMHead(kind, Xw.shape[2], Xw.shape[1])
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    Xt, yt, Ct = torch.tensor(Xw, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)
    w = _balanced_w(y)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 128):
            ix = perm[b:b+128]
            lo, c, contrib = m(Xt[ix])
            loss = (F.binary_cross_entropy_with_logits(lo, yt[ix], reduction="none") * w[ix]).mean()
            if c is not None:
                ok = torch.isfinite(Ct[ix])
                loss = loss + F.mse_loss(c[ok], Ct[ix][ok]) + 1e-2 * (contrib ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def run_grid(M, fold, LM=None, WV=None, cnn_oof=None, train_mask=None, fuse_cnn=False, log=print):
    use = M.group.isin(["<13", "18+"]).values
    y = M.y.values
    N = len(M)
    if train_mask is not None:
        use = use & train_mask
    R = {}
    def slot(name, physics, deep, emb):
        R[name] = dict(logit=np.zeros(N), emb=emb, physics=physics, deep=deep, extra={})
        return R[name]
    Xraw = M[FEATS].values.astype(float)
    MF = mfcc_stats(LM) if LM is not None else None
    s_lr_phys = slot("physics + logistic regression", True, False, Xraw)
    s_xgb_phys = slot("physics + XGBoost", True, False, Xraw)
    s_nam = slot("physics NAM (monotone)", True, True, Xraw)
    if MF is not None:
        s_lr_mf = slot("MFCC stats + logistic regression", False, False, MF)
        s_xgb_mf = slot("MFCC stats + XGBoost", False, False, MF)
    if WV is not None:
        WVf = WV.astype(np.float32)
        s_probe = slot("WavLM probe (pretrained)", False, True, WVf.mean(1))
        s_cbm = slot("WavLM physics concept bottleneck", True, True, WVf.mean(1))
    if cnn_oof is not None:
        R["CNN on log-mel (from scratch)"] = dict(logit=cnn_oof["oof"], emb=cnn_oof["emb"], physics=False, deep=True, extra={})
    for f in range(5):
        tr, te = fold != f, fold == f
        trm = tr & use
        mu, sd = np.nanmean(Xraw[tr], 0), np.nanstd(Xraw[tr], 0) + 1e-9
        X = np.nan_to_num((Xraw - mu) / sd)
        spw = (1 - y[trm].mean()) / y[trm].mean()
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[trm], y[trm])
        s_lr_phys["logit"][te] = lr.decision_function(X[te])
        gb = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, scale_pos_weight=spw).fit(X[trm], y[trm])
        s_xgb_phys["logit"][te] = gb.predict(X[te], output_margin=True)
        s_xgb_phys["extra"][f] = (gb, X[te])
        nam = fit_nam(X[trm], y[trm], seed=f)
        with torch.no_grad():
            c = nam.contributions(torch.tensor(X[te], dtype=torch.float32))
            s_nam["logit"][te] = (c.sum(1) + nam.bias).numpy()
            s_nam["extra"][f] = (c - nam.centers).numpy()
        if MF is not None:
            p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced")).fit(MF[trm], y[trm])
            s_lr_mf["logit"][te] = p.decision_function(MF[te])
            sc = StandardScaler().fit(MF[trm])
            g2 = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, scale_pos_weight=spw).fit(sc.transform(MF[trm]), y[trm])
            s_xgb_mf["logit"][te] = g2.predict(sc.transform(MF[te]), output_margin=True)
        if WV is not None:
            Ct = (Xraw - mu) / sd
            pr = fit_wavlm(WVf[trm], y[trm], Ct[trm], "probe", seed=f)
            cb = fit_wavlm(WVf[trm], y[trm], Ct[trm], "cbm", seed=f)
            with torch.no_grad():
                xt = torch.tensor(WVf[te])
                lo_p = pr(xt)[0].numpy()
                lo_c, cp, contrib = cb(xt)
                s_probe["logit"][te] = lo_p
                s_cbm["logit"][te] = lo_c.numpy()
                s_cbm["extra"][f] = dict(concepts=cp.numpy(), contrib=contrib.numpy(), praat=Ct[te])
        log(f"fold {f} done")
    def phys_xgb(tr, ev):
        mu, sd = np.nanmean(Xraw[tr], 0), np.nanstd(Xraw[tr], 0) + 1e-9
        X = np.nan_to_num((Xraw - mu) / sd)
        spw = (1 - y[tr].mean()) / y[tr].mean()
        return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, scale_pos_weight=spw).fit(X[tr], y[tr]).predict(X[ev], output_margin=True)
    if WV is not None:
        def wavlm_probe(tr, ev):
            m = fit_wavlm(WVf[tr], y[tr], np.full((len(tr), len(FEATS)), np.nan), "probe", seed=len(tr))
            with torch.no_grad():
                return m(torch.tensor(WVf[ev]))[0].numpy()
        T, _ = stacked_fusion(M, fold, {"physics XGBoost": phys_xgb, "WavLM probe": wavlm_probe}, use, log=log)
        R["WavLM + physics (stacked)"] = dict(logit=T, emb=None, physics=True, deep=True, extra={})
    if fuse_cnn and LM is not None:
        Lp = [CL.prep(x) for x in LM]
        T, _ = stacked_fusion(M, fold, {"physics XGBoost": phys_xgb, "CNN": lambda tr, ev: CL.train_cnn(Lp, y, tr, ev, seed=len(tr))[0]}, use, log=log)
        R["CNN + physics (stacked)"] = dict(logit=T, emb=None, physics=True, deep=True, extra={})
    return R


def audit_labels(M, f0_col="log_f0", max_child_age=12, f0_floor_hz=165.0):
    sp = M.groupby("speaker").agg(age=("age", "first"), f0=(f0_col, lambda v: float(np.exp(np.nanmedian(v)))))
    flagged = sp[(sp.age <= max_child_age) & (sp.f0 < f0_floor_hz)]
    return set(flagged.index), flagged


def stacked_fusion(M, fold, base_fns, use, inner=3, seed=0, log=print):
    y = M.y.values
    out = np.zeros(len(M))
    weights = []
    for f in range(5):
        tr = np.where((fold != f) & use)[0]
        te = np.where(fold == f)[0]
        sp = M.iloc[tr].drop_duplicates("speaker")[["speaker", "y"]]
        Z = np.zeros((len(tr), len(base_fns)))
        for a, b in SKF(inner, shuffle=True, random_state=seed).split(sp.speaker, sp.y):
            in_b = np.isin(M.speaker.values[tr], sp.speaker.values[b])
            for j, fn in enumerate(base_fns.values()):
                Z[in_b, j] = fn(tr[~in_b], tr[in_b])
        st = LogisticRegression(class_weight="balanced").fit(Z, y[tr])
        weights.append(st.coef_[0])
        Zte = np.column_stack([fn(tr, te) for fn in base_fns.values()])
        out[te] = st.decision_function(Zte)
        log(f"fusion fold {f}: weights {dict(zip(base_fns, np.round(st.coef_[0], 2)))}")
    return out, np.array(weights)
