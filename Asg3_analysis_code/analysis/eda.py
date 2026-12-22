import sys, re, numpy as np, pandas as pd
D = sys.argv[1]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
norm = lambda c: re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip().lower()).strip("_")
tr = pd.read_csv(f"{D}/train.csv"); te = pd.read_csv(f"{D}/test.csv"); tr.columns = [norm(c) for c in tr.columns]; te.columns = [norm(c) for c in te.columns]
feats = [c for c in te.columns if c != "id"]; y = tr.quality
print("shapes", tr.shape, te.shape, "| NaN", int(tr.isna().sum().sum()), int(te.isna().sum().sum()), "| non-integer labels", int((y != y.round()).sum()))
vc = y.value_counts().sort_index(); print("\nlabel counts:\n", pd.DataFrame({"n": vc, "pct": (100 * vc / len(y)).round(2)}).T.to_string())
print("label mean %.4f sd %.4f" % (y.mean(), y.std()))
st = pd.DataFrame({"nunique_tr": tr[feats].nunique(), "nunique_te": te[feats].nunique(), "min": tr[feats].min(), "max": tr[feats].max(),
                   "spearman_q": [tr[c].corr(y, method="spearman") for c in feats], "pearson_q": [tr[c].corr(y) for c in feats]}).round(4)
print("\nfeatures:\n", st.sort_values("spearman_q", key=abs, ascending=False).to_string())
print("\nid vs quality: spearman %.4f | quality mean by id decile:" % tr.id.corr(y, method="spearman"), tr.groupby(pd.qcut(tr.id, 10, labels=False)).quality.mean().round(3).tolist())
# duplicates
print("\nexact duplicate feature rows in train:", int(tr.duplicated(feats).sum()), "| test rows whose 11 features appear in train:", int(te[feats].merge(tr[feats].drop_duplicates(), on=feats, how="inner").shape[0]))
d = tr[tr.duplicated(feats, keep=False)].groupby(feats).quality.agg(["count", "nunique"]);
if len(d): print("  duplicate groups:", len(d), "| groups with conflicting labels:", int((d["nunique"] > 1).sum()))
# alcohol structure
a = tr.alcohol; print("\nalcohol: nunique", a.nunique(), "| share with one decimal:", round(float((np.abs(a * 10 - np.round(a * 10)) < 1e-6).mean()), 4), "| range", a.min(), a.max())
g = tr.groupby("alcohol").quality.agg(["count", "mean", "std"]); g = g[g["count"] >= 100].round(3)
print("mean quality by alcohol value (n>=100):\n", g.T.to_string())
b = pd.cut(a, [0, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 20]); print("\nlabel distribution (%) by alcohol band:\n", (pd.crosstab(b, y, normalize="index") * 100).round(1).assign(n=b.value_counts().sort_index().values, mean=tr.groupby(b, observed=False).quality.mean().round(3).values).to_string())
# variance of y explained by alcohol value (eta^2), and by any single feature (binned into 30 quantile bins)
def eta2(x):
    k = x if x.nunique() <= 200 else pd.qcut(x, 30, duplicates="drop"); m = y.groupby(k, observed=True).transform("mean"); return 1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("\nin-sample share of label variance explained by each feature alone (group means):\n", pd.Series({c: eta2(tr[c]) for c in feats}).sort_values(ascending=False).round(4).to_string())
# residual after alcohol group mean vs other features
r = y - y.groupby(a).transform("mean")
print("\nSpearman of other features with the residual after the alcohol group-mean (in-sample):\n", pd.Series({c: tr[c].corr(r, method="spearman") for c in feats if c != "alcohol"}).sort_values(key=abs, ascending=False).round(4).to_string())
# train vs test marginals
print("\ntrain vs test means:\n", pd.DataFrame({"train": tr[feats].mean(), "test": te[feats].mean(), "train_sd": tr[feats].std(), "test_sd": te[feats].std()}).round(4).T.to_string())
print("\nfeature-feature Spearman (train):\n", tr[feats].corr(method="spearman").round(2).to_string())
