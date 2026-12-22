"""Shared helpers. qwk / cut / thr_nmcd / folds_of / crossfit are copied from the user's v4lib.py so numbers are comparable."""
import re, numpy as np, pandas as pd, warnings
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
NJ = 2; SEED = 42; LO, HI = 3, 8
norm = lambda c: re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip().lower()).strip("_")
def load(D):
    tr = pd.read_csv(f"{D}/train.csv"); te = pd.read_csv(f"{D}/test.csv"); tr.columns = [norm(c) for c in tr.columns]; te.columns = [norm(c) for c in te.columns]
    feats = [c for c in te.columns if c != "id"]; return tr[feats].reset_index(drop=True), tr["quality"].round().astype(int).values, te[feats].reset_index(drop=True), te["id"].values, feats
def qwk(yt, yp, lo=LO, hi=HI):
    K = hi - lo + 1; yt = np.asarray(yt, int) - lo; yp = np.clip(np.asarray(yp, int) - lo, 0, K - 1)
    O = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K).astype(float); i = np.arange(K)
    W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum(); return 1 - (W * O).sum() / (W * E).sum()
def cut(p, thr, lo=LO): return lo + np.digitize(np.asarray(p), np.sort(thr))
def thr_nmcd(p, y, lo=LO, hi=HI):
    p = np.asarray(p, float); f = lambda t: -qwk(y, cut(p, t, lo), lo, hi)
    best = np.arange(lo, hi) + 0.5; bf = f(best)
    r = minimize(f, best, method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-4, fatol=1e-7))
    if r.fun < bf: best, bf = np.sort(r.x), r.fun
    for _ in range(2):
        for i in range(len(best)):
            a = best[i - 1] if i else best[i] - 0.75; b = best[i + 1] if i < len(best) - 1 else best[i] + 0.75
            for c in np.linspace(a, b, 81)[1:-1]:
                t = best.copy(); t[i] = c; v = f(t)
                if v < bf - 1e-12: best, bf = t, v
    return np.sort(best)
def folds_of(y, k=10, seed=SEED): return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
def crossfit(s, y, folds, thr=thr_nmcd):
    pred = np.zeros(len(y), int); fq = []
    for _, va in folds:
        m = np.ones(len(y), bool); m[va] = False; t = thr(s[m], y[m]); pred[va] = cut(s[va], t); fq.append(qwk(y[va], pred[va]))
    return dict(mean=float(np.mean(fq)), std=float(np.std(fq)), folds=np.array(fq), pred=pred)
def paired(a, b):
    d = np.asarray(a) - np.asarray(b); K = len(d); return float(d.mean()), float(np.std(d, ddof=1) * np.sqrt(1 / K + 1 / (K - 1)))
def cv_fit(make, X, y, Xte, folds, seed=SEED):
    oof = np.zeros(len(y)); te = np.zeros(len(Xte))
    for k, (tr, va) in enumerate(folds):
        m = make(seed + k).fit(X.iloc[tr], y[tr]); oof[va] = m.predict(X.iloc[va]); te += m.predict(Xte) / len(folds)
    return oof, te
LGBH = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=200, reg_lambda=10, subsample=0.8, colsample_bytree=0.8)
def lgb_reg(seed, **p):
    import lightgbm as lgb; return lgb.LGBMRegressor(random_state=seed, n_jobs=NJ, verbose=-1, subsample_freq=1, **{**LGBH, **p})
