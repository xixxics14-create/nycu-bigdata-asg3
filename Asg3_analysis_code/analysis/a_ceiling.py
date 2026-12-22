import sys, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); from lib import *
X, y, Xte, ids, feats = load(sys.argv[1]); OUT = sys.argv[3]; folds = folds_of(y); t0 = time.time()
band = np.clip(np.floor(X.alcohol.values + 1e-9).astype(int), 8, 13); bte = np.clip(np.floor(Xte.alcohol.values + 1e-9).astype(int), 8, 13)
print("alcohol integer band: train share %", (pd.Series(band).value_counts(normalize=True).sort_index() * 100).round(2).to_dict(), "| test share %", (pd.Series(bte).value_counts(normalize=True).sort_index() * 100).round(2).to_dict())
print("label distribution (%) inside each integer band:\n", (pd.crosstab(band, y, normalize="index") * 100).round(1).assign(n=pd.Series(band).value_counts().sort_index().values, mean=pd.Series(y).groupby(band).mean().round(3).values, sd=pd.Series(y).groupby(band).std().round(3).values).to_string())
# is quality flat INSIDE a band?  slope of quality on the decimal part of alcohol, per band
for b in (9, 10, 11, 12):
    m = band == b; fr = X.alcohol.values[m] - b; sl = np.polyfit(fr, y[m], 1)[0]; se = np.std(y[m]) / (np.std(fr) * np.sqrt(m.sum()))
    print(f"  band {b}: slope of quality on the decimal part = {sl:+.3f} (se {se:.3f}), n={m.sum()}")
print("jumps in mean quality across the integer boundary (x.9 -> next .0):", {b: round(float(y[np.isclose(X.alcohol, b)].mean() - y[np.isclose(X.alcohol, b - 0.1)].mean()), 3) for b in (10, 11, 12)})

# ---- (1) EXACT best rule 'integer alcohol band -> one quality label': enumerate every map
bands = np.arange(8, 14); C = np.array([[np.sum((band == b) & (y == c)) for c in range(LO, HI + 1)] for b in bands], float)   # counts[band, true]
K = 6; i = np.arange(K); W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2
def q_of_map(mp, C=C):
    O = np.zeros((K, K));
    for b, c in enumerate(mp): O[:, c] += C[b]
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); return 1 - (W * O).sum() / (W * E).sum()
best = max(itertools.product(range(K), repeat=len(bands)), key=q_of_map)
print("\n(1) best single-label-per-band rule, all 6^6 maps enumerated, in-sample QWK = %.4f ; map:" % q_of_map(best), {int(b): int(c + LO) for b, c in zip(bands, best)})
# cross-fitted version (map chosen on 9 folds, scored on the 10th)
fq = []
for tr, va in folds:
    Ct = np.array([[np.sum((band[tr] == b) & (y[tr] == c)) for c in range(LO, HI + 1)] for b in bands], float)
    mp = max(itertools.product(range(K), repeat=len(bands)), key=lambda m: q_of_map(m, Ct)); fq.append(qwk(y[va], np.array(mp)[band[va] - 8] + LO))
band_folds = np.array(fq); print("    cross-fitted (same 10 folds as the notebooks): %.4f +- %.4f" % (band_folds.mean(), band_folds.std()))
natural = qwk(y, band - 4); print("    the plain rule 'quality = integer part of alcohol - 4' (9->5, 10->6, 11->7, 12->8): QWK = %.4f" % qwk(y, np.clip(band, 9, 12) - 4))

# ---- (2) reproduce the notebook rows on my harness
res = {}
def run(name, make, cols=None, save=False):
    A, T = (X[cols], Xte[cols]) if cols else (X, Xte); o, t = cv_fit(make, A, y, T, folds); r = crossfit(o, y, folds); res[name] = dict(r, oof=o, test=t)
    print(f"  {name:58s} QWK {r['mean']:.4f} +- {r['std']:.4f}   [{time.time()-t0:.0f}s]", flush=True); return r
print("\n(2) LightGBM-Huber (the notebook's R3 settings) + cross-fitted cut-points")
run("all 11 features  (notebook reports 0.4231)", lambda s: lgb_reg(s, objective="huber", alpha=1.0))
run("alcohol only     (notebook reports 0.4196)", lambda s: lgb_reg(s, objective="huber", alpha=1.0), ["alcohol"])
run("alcohol + sulphates + total SO2", lambda s: lgb_reg(s, objective="huber", alpha=1.0), ["alcohol", "sulphates", "total_sulfur_dioxide"])
run("the 10 features WITHOUT alcohol", lambda s: lgb_reg(s, objective="huber", alpha=1.0), [f for f in feats if f != "alcohol"])
for a, b in [("all 11 features  (notebook reports 0.4231)", "alcohol only     (notebook reports 0.4196)"), ("alcohol + sulphates + total SO2", "alcohol only     (notebook reports 0.4196)")]:
    d, se = paired(res[a]["folds"], res[b]["folds"]); print(f"    paired: [{a.split('  ')[0]}] - [alcohol only] = {d:+.4f} (corrected se {se:.4f})")
d, se = paired(res["alcohol only     (notebook reports 0.4196)"]["folds"], band_folds); print(f"    paired: [alcohol only, LightGBM] - [integer-band rule] = {d:+.4f} (corrected se {se:.4f})")

# ---- (3) is anything left after the band?  out-of-fold R^2 of the within-band residual, and can the rare labels be detected at all?
from sklearn.metrics import roc_auc_score; import lightgbm as lgb
bm = np.zeros(len(y));
for tr, va in folds: bm[va] = pd.Series(y[tr]).groupby(band[tr]).mean().reindex(band[va]).fillna(y[tr].mean()).values
r = y - bm; print("\n(3) out-of-fold R^2 of quality: integer-band mean alone = %.4f" % (1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2)))
for nm, cols in [("other 10 features", [f for f in feats if f != "alcohol"]), ("all 11 (incl. exact alcohol)", feats)]:
    for leaves, mcs in [(7, 200), (15, 50)]:
        o, _ = cv_fit(lambda s: lgb_reg(s, num_leaves=leaves, max_depth=-1 if leaves > 7 else 3, min_child_samples=mcs), X[cols], r, Xte[cols], folds)
        print(f"    residual-after-band predicted from {nm:28s} (leaves {leaves}, min_child {mcs}): extra R^2 = {1 - np.sum((r - o) ** 2) / np.sum(r ** 2):+.4f}", flush=True)
for nm, tgt in [("quality <= 4", (y <= 4).astype(int)), ("quality == 8", (y == 8).astype(int)), ("quality >= 7", (y >= 7).astype(int))]:
    for lab, cols in [("all 11", feats), ("alcohol only", ["alcohol"]), ("without alcohol", [f for f in feats if f != "alcohol"])]:
        o = np.zeros(len(y))
        for k, (tr, va) in enumerate(folds):
            m = lgb.LGBMClassifier(random_state=SEED + k, n_jobs=NJ, verbose=-1, subsample_freq=1, **LGBH).fit(X[cols].iloc[tr], tgt[tr]); o[va] = m.predict_proba(X[cols].iloc[va])[:, 1]
        print(f"    out-of-fold AUC for [{nm}] from {lab:16s}: {roc_auc_score(tgt, o):.4f}", flush=True)
np.savez(f"{OUT}/a.npz", band=band, bte=bte, band_folds=band_folds, **{f"oof{j}": v["oof"] for j, v in enumerate(res.values())}, **{f"te{j}": v["test"] for j, v in enumerate(res.values())}, **{f"f{j}": v["folds"] for j, v in enumerate(res.values())})
print(f"done {time.time()-t0:.0f}s")
