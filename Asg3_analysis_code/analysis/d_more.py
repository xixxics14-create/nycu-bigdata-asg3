import sys, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); from lib import *
from scipy.optimize import nnls
X, y, Xte, ids, feats = load(sys.argv[1]); OUT = sys.argv[3]; folds = folds_of(y); t0 = time.time()
A = np.load(f"{OUT}/a.npz"); band, bte, band_folds, r3, r3f = A["band"], A["bte"], A["band_folds"], A["oof0"], A["f0"]
def rep(name, r):
    d1, s1 = paired(r["folds"], r3f); d2, s2 = paired(r["folds"], band_folds); print(f"  {name:66s} {r['mean']:.4f}  vs LightGBM {d1:+.4f} ({s1:.4f})  vs band rule {d2:+.4f} ({s2:.4f})  [{time.time()-t0:.0f}s]", flush=True)
print("other learner families, all 11 raw features, cross-fitted cut-points (reference: LightGBM-Huber 0.4231, band rule 0.4199)")
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor; from sklearn.neural_network import MLPRegressor; from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
import lightgbm as lgb
O = {}
for nm, mk in [("kNN, k=300 (standardised)", lambda s: make_pipeline(StandardScaler(), KNeighborsRegressor(300, n_jobs=2))),
               ("MLP 32-16, early stopping (standardised)", lambda s: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=300, random_state=s))),
               ("HistGradientBoosting, 8 leaves, 200 iters, lr 0.03", lambda s: HistGradientBoostingRegressor(max_leaf_nodes=8, max_iter=200, learning_rate=0.03, min_samples_leaf=200, l2_regularization=10, random_state=s)),
               ("ExtraTrees, min_leaf 100", lambda s: ExtraTreesRegressor(300, min_samples_leaf=100, max_features=0.5, n_jobs=2, random_state=s))]:
    o, _ = cv_fit(mk, X, y, Xte, folds); O[nm] = o; rep(nm, crossfit(o, y, folds))
# classifier heads: P(quality>=7), P(quality<=5)
P = {}
for nm, tgt in [("p_ge7", (y >= 7).astype(int)), ("p_le5", (y <= 5).astype(int))]:
    o = np.zeros(len(y))
    for k, (tr, va) in enumerate(folds):
        o[va] = lgb.LGBMClassifier(random_state=SEED + k, n_jobs=NJ, verbose=-1, subsample_freq=1, **LGBH).fit(X.iloc[tr], tgt[tr]).predict_proba(X.iloc[va])[:, 1]
    P[nm] = o
bm = np.zeros(len(y))
for tr, va in folds: bm[va] = pd.Series(y[tr]).groupby(band[tr]).mean().reindex(band[va]).fillna(y[tr].mean()).values
# stacking, weights AND cut-points fitted on the training folds only (same as the notebook's crossfit)
def crossfit_stack(M, lin=True):
    fq = []
    for _, va in folds:
        m = np.ones(len(y), bool); m[va] = False
        if lin:
            Z = np.column_stack([M, np.ones(len(y))]); w = np.linalg.lstsq(Z[m], y[m].astype(float), rcond=None)[0]; s = Z @ w
        else:
            w, _ = nnls(M[m], y[m].astype(float)); s = M @ w
        t = thr_nmcd(s[m], y[m]); fq.append(qwk(y[va], cut(s[va], t)))
    return dict(mean=float(np.mean(fq)), std=float(np.std(fq)), folds=np.array(fq))
print("\nstacking on out-of-fold columns")
rep("LightGBM + P(>=7) + P(<=5)  (linear stack)", crossfit_stack(np.column_stack([r3, P["p_ge7"], P["p_le5"]])))
rep("LightGBM + band mean + P(>=7) + P(<=5) + kNN + MLP (linear stack)", crossfit_stack(np.column_stack([r3, bm, P["p_ge7"], P["p_le5"], O["kNN, k=300 (standardised)"], O["MLP 32-16, early stopping (standardised)"]])))
rep("LightGBM + kNN + MLP + HGB + ExtraTrees (NNLS, as in the notebook)", crossfit_stack(np.column_stack([r3] + list(O.values())), lin=False))
# semi-supervised use of test.csv: pseudo-label the test rows with LightGBM's own prediction and refit on train+test
print("\nusing test.csv features (allowed file): self-training with pseudo-labels")
oof = np.zeros(len(y))
for k, (tr, va) in enumerate(folds):
    m1 = lgb_reg(SEED + k, objective="huber", alpha=1.0).fit(X.iloc[tr], y[tr]); pl = m1.predict(Xte)
    m2 = lgb_reg(SEED + k, objective="huber", alpha=1.0).fit(pd.concat([X.iloc[tr], Xte]), np.r_[y[tr], pl], sample_weight=np.r_[np.ones(len(tr)), 0.5 * np.ones(len(Xte))]); oof[va] = m2.predict(X.iloc[va])
rep("LightGBM self-training on train + pseudo-labelled test", crossfit(oof, y, folds))
# within each integer band, do the other 10 features explain anything out-of-fold?
print("\nwithin-band check: out-of-fold R^2 of quality from the other 10 features, model fitted inside the band only")
oth = [f for f in feats if f != "alcohol"]
for b in (9, 10, 11, 12):
    ix = np.where(band == b)[0]; yb = y[ix].astype(float); o = np.zeros(len(ix)); fb = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ix, y[ix]))
    for k, (tr, va) in enumerate(fb):
        o[va] = lgb_reg(SEED + k, n_estimators=200, min_child_samples=max(50, len(ix) // 40)).fit(X[oth].iloc[ix[tr]], yb[tr]).predict(X[oth].iloc[ix[va]])
    base = np.zeros(len(ix));
    for tr, va in fb: base[va] = yb[tr].mean()
    print(f"  band {b}: n={len(ix):5d}  R^2 = {1 - np.sum((yb - o) ** 2) / np.sum((yb - base) ** 2):+.4f}")
# row-order check: does the label of the neighbouring id carry information?
r = y - pd.Series(y).groupby(band).transform("mean").values
print("\nrow-order check: correlation of the band-residual with the next row's (id+1): %.4f ; with id+2: %.4f  (se about %.4f)" % (np.corrcoef(r[:-1], r[1:])[0, 1], np.corrcoef(r[:-2], r[2:])[0, 1], 1 / np.sqrt(len(y))))
print(f"done {time.time()-t0:.0f}s")
