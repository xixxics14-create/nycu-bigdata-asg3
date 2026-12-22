"""Per-fold QWK for every model shown in the report, computed with the submitted pipeline's own functions (v4lib) and folds.
Adds three rule-based rows the Kaggle notebook did not have, and corrects F2 (cut-points searched by Nelder-Mead on a 4-valued score)."""
import sys, itertools, json, numpy as np, pandas as pd
V4, D, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; sys.path.insert(0, V4)
from v4lib import *
from sklearn.tree import DecisionTreeRegressor
X, y, Xte, ids, feats = load(f"{D}/train.csv", f"{D}/test.csv"); lo, hi = 3, 8; folds = folds_of(y, 10, 42); SEED = 42
LGBH = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=200, reg_lambda=10, subsample=0.8, colsample_bytree=0.8)
XGBH = dict(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=100, reg_lambda=30, subsample=0.8, colsample_bytree=0.8)
CEBM = dict(outer_bags=8, max_rounds=2000, learning_rate=0.01, min_samples_leaf=50)
F = {}                                                            # name -> per-fold QWK
def cf(o, thr="nmcd"): return crossfit(o, y, folds, lo, hi, thr=thr)
def oof_of(spec): return cv_model(spec, X, y, Xte, folds, SEED)[0]
K = 6; i_ = np.arange(K); W = (i_[:, None] - i_[None, :]) ** 2 / (K - 1) ** 2
def best_map(g, yy):
    u = np.unique(g); C = np.array([[np.sum((g == v) & (yy == c)) for c in range(lo, hi + 1)] for v in u], float)
    def q(mp):
        O = np.zeros((K, K))
        for b, c in enumerate(mp): O[:, c] += C[b]
        E = np.outer(O.sum(1), O.sum(0)) / O.sum(); return 1 - (W * O).sum() / (W * E).sum()
    return dict(zip(u, np.array(max(itertools.product(range(K), repeat=len(u)), key=q)) + lo))
def cf_map(g):                                                    # group -> label map chosen on the 9 training folds
    fq = []
    for tr, va in folds:
        mp = best_map(g[tr], y[tr]); fq.append(qwk(y[va], np.array([mp.get(v, 5) for v in g[va]]), lo, hi))
    return np.array(fq)
band = np.clip(np.floor(X.alcohol.values + 1e-9).astype(int), 8, 13)
# --- rule rows
F["B0"] = np.array([qwk(y[va], np.clip(band[va], 9, 12) - 4, lo, hi) for _, va in folds])
F["B1"] = cf_map(band)
g4 = np.zeros(len(y), int)                                        # the 4-leaf tree's bands, re-learned on each training fold
fq = []
for k, (tr, va) in enumerate(folds):
    t = DecisionTreeRegressor(max_leaf_nodes=4, min_samples_leaf=100, random_state=SEED + k).fit(X[["alcohol"]].iloc[tr], y[tr])
    e = np.sort(t.tree_.threshold[t.tree_.feature >= 0]); gt = np.digitize(X.alcohol.values[tr], e); gv = np.digitize(X.alcohol.values[va], e)
    mp = best_map(gt, y[tr]); fq.append(qwk(y[va], np.array([mp[v] for v in gv]), lo, hi))
F["F2c"] = np.array(fq)
F["F2_nm"] = cf(oof_of(dict(kind="alc_rule", params=dict(leaves=4))))["folds"]          # as in the notebook (Nelder-Mead cut-points)
# --- model rows (same specs as run_v4.py)
ridge = oof_of(dict(kind="ridge", params=dict(alpha=1.0))); F["S1"] = cf(ridge, "round")["folds"]; F["S2"] = cf(ridge)["folds"]
F["R1"] = cf(oof_of(dict(kind="lgb_reg", params=dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0))))["folds"]
lgb0 = oof_of(dict(kind="lgb_reg", params=dict(LGBH, objective="huber", alpha=1.0))); xgb0 = oof_of(dict(kind="xgb_reg", params=XGBH)); alc0 = oof_of(dict(kind="alc_te", params=dict(k=10)))
F["R3"] = cf(lgb0)["folds"]; F["XGB"] = cf(xgb0)["folds"]; F["ALC"] = cf(alc0)["folds"]; F["F1"] = cf(cv_model(dict(kind="lgb_reg", params=dict(LGBH, objective="huber", alpha=1.0), feats=["alcohol"]), X, y, Xte, folds, SEED)[0])["folds"]
F["E1"] = cf(np.column_stack([lgb0, xgb0, alc0]))["folds"]
E = np.load(f"{OUT}/artifacts/ensemble_scores.npz"); F["E2"] = cf(np.column_stack([E["oof_lgb_huber"], E["oof_xgb_reg"], E["oof_alc_te"]]))["folds"]
C = np.load(f"{OUT}/artifacts/cebm_scores.npz"); F["M3"] = cf(C["oof"])["folds"]
F["M2"] = cf(oof_of(dict(kind="cebm", params=dict(CEBM, pairs=False))))["folds"]
abl = pd.read_csv(f"{OUT}/tables/ablation_v4.csv").set_index("step").qwk_mean
for s in ["S1", "S2", "R1", "R3", "F1", "M2", "M3", "E1", "E2"]: assert abs(F[s].mean() - abl[s]) < 5e-5, (s, F[s].mean(), abl[s])
assert abs(F["F2_nm"].mean() - abl["F2"]) < 5e-5
print("all recomputed means match ablation_v4.csv")
rows = []
for k, v in F.items():
    d3, s3 = paired(v, F["R3"])[:2]; dm, sm = paired(v, F["M3"])[:2]
    rows.append(dict(key=k, qwk_mean=round(v.mean(), 4), qwk_std=round(v.std(), 4), d_vs_R3=round(d3, 4), se_vs_R3=round(s3, 4), d_vs_M3=round(dm, 4), se_vs_M3=round(sm, 4)))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/tables/report_rows.csv", index=False); print(T.to_string(index=False))
np.savez(f"{OUT}/artifacts/report_folds.npz", **F)
d, s = paired(F["F2c"], F["F2_nm"])[:2]; print(f"F2 corrected minus F2 as reported: {d:+.4f} (se {s:.4f}); fold QWKs as reported: {np.round(F['F2_nm'], 4).tolist()}")
