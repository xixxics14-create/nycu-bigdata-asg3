import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); from lib import *
from sklearn.tree import DecisionTreeRegressor
X, y, Xte, ids, feats = load(sys.argv[1]); folds = folds_of(y)
# the notebook's F2 row: 4-leaf tree on alcohol, then thr_nmcd cut-points (cross-fitted)
oof = np.zeros(len(y))
for k, (tr, va) in enumerate(folds):
    m = DecisionTreeRegressor(max_leaf_nodes=4, min_samples_leaf=100, random_state=SEED + k).fit(X[["alcohol"]].iloc[tr], y[tr]); oof[va] = m.predict(X[["alcohol"]].iloc[va])
    if k == 0: print("tree split points on alcohol (fold 0):", np.sort(m.tree_.threshold[m.tree_.feature >= 0]).round(3))
K = 6; i = np.arange(K); W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2
def best_map(leaf, yy):                      # exact: every map leaf -> label
    u = np.unique(leaf); C = np.array([[np.sum((leaf == v) & (yy == c)) for c in range(LO, HI + 1)] for v in u], float)
    def q(mp):
        O = np.zeros((K, K))
        for b, c in enumerate(mp): O[:, c] += C[b]
        E = np.outer(O.sum(1), O.sum(0)) / O.sum(); return 1 - (W * O).sum() / (W * E).sum()
    mp = max(itertools.product(range(K), repeat=len(u)), key=q); return dict(zip(u, np.array(mp) + LO))
a, b = [], []
for k, (tr, va) in enumerate(folds):
    # leaves are identified by rank of the leaf value inside the fold (leaf values differ slightly between fold models)
    t = thr_nmcd(oof[tr], y[tr]); pa = cut(oof[va], t); a.append(qwk(y[va], pa))
    lt = pd.Series(oof[tr]).round(6); lv = pd.Series(oof[va]).round(6)
    # exact map needs a common leaf id: use the leaf's alcohol band (train-fold OOF comes from 9 different trees) -> bin by alcohol at 10/11/12
    bt = np.digitize(X.alcohol.values[tr], [9.95, 10.95, 11.95]); bv = np.digitize(X.alcohol.values[va], [9.95, 10.95, 11.95]); mp = best_map(bt, y[tr]); pb = np.array([mp[v] for v in bv]); b.append(qwk(y[va], pb))
    print(f"fold {k}: thr_nmcd on the 4-valued score -> QWK {a[-1]:.4f}, labels used {sorted(set(pa))}, cut-points {np.round(t,3)} | exact best 4-band map {mp} -> QWK {b[-1]:.4f}")
print("F2 as in the notebook: %.4f +- %.4f | same 4 bands with the exact best map: %.4f +- %.4f" % (np.mean(a), np.std(a), np.mean(b), np.std(b)))
