"""ASG3 v4 core library: data loading, strict cross-fitted CV, paired significance test, QWK cut-points,
regularised model zoo and the Concept-Additive EBM (intrinsically interpretable main model).
Uses ONLY the competition files (train.csv / test.csv / sample_submission.csv). All randomness is seeded."""
from __future__ import annotations
import os, re, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
NJ = int(os.environ.get("ASG3_NJOBS", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)))

# ------------------------------------------------------------------ data
def norm_col(c): return re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip().lower()).strip("_")

def load(train_path, test_path):
    """Returns the RAW physicochemical features only (v4: no engineered features in the final models)."""
    tr = pd.read_csv(train_path); te = pd.read_csv(test_path)
    tr.columns = [norm_col(c) for c in tr.columns]; te.columns = [norm_col(c) for c in te.columns]
    feats = [c for c in te.columns if c != "id"]
    y = tr["quality"].round().astype(int).values
    return tr[feats].reset_index(drop=True), y, te[feats].reset_index(drop=True), te["id"].values, feats

RATIOS = {  # name: (numerator, denominator) - the v3 "domain ratio" features, kept ONLY for the feature ablation
    "alcohol_density": ("alcohol", "density"), "so2_ratio": ("total_sulfur_dioxide", "free_sulfur_dioxide"),
    "acidity_ratio": ("fixed_acidity", "volatile_acidity"), "alcohol_sugar": ("alcohol", "residual_sugar")}

def add_ratio_features(df, names):
    df = df.copy()
    for n in names:
        a, b = RATIOS[n]
        if a in df.columns and b in df.columns: df[n] = df[a] / (df[b] + 1e-6)
    return df

# Domain concepts = disjoint groups of raw features (the "bottleneck" of the Concept-Additive EBM).
CONCEPTS = {
    "alcohol_body":  ["alcohol", "density"],
    "acidity":       ["fixed_acidity", "volatile_acidity", "citric_acid", "ph"],
    "preservatives": ["free_sulfur_dioxide", "total_sulfur_dioxide", "sulphates"],
    "sweet_salt":    ["residual_sugar", "chlorides"],
}
def concept_map(feats, concepts=None):
    """concept -> features present in `feats`; any unassigned feature goes to an explicit 'other' concept."""
    concepts = concepts or CONCEPTS
    cm = {c: [f for f in fs if f in feats] for c, fs in concepts.items()}
    cm = {c: fs for c, fs in cm.items() if fs}
    rest = [f for f in feats if not any(f in fs for fs in cm.values())]
    if rest: cm["other"] = rest
    return cm

# ------------------------------------------------------------------ metric / thresholds
def qwk(yt, yp, lo, hi):
    K = hi - lo + 1; yt = np.asarray(yt, int) - lo; yp = np.clip(np.asarray(yp, int) - lo, 0, K - 1)
    O = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K).astype(float); i = np.arange(K)
    W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def cut(p, thr, lo): return lo + np.digitize(np.asarray(p), np.sort(thr))

def thr_nmcd(p, y, lo, hi):
    """Nelder-Mead from .5 cut-points, then coordinate-descent polish."""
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

def thr_bagged(p, y, lo, hi, B=9, seed=0):
    """Median of NM+CD thresholds fit on B bootstrap resamples (variance-reduced cut-points)."""
    rng = np.random.default_rng(seed); p = np.asarray(p); y = np.asarray(y); T = []
    for _ in range(B):
        i = rng.integers(0, len(p), len(p)); T.append(thr_nmcd(p[i], y[i], lo, hi))
    return np.sort(np.median(T, 0))

def thr_round(p, y, lo, hi): return np.arange(lo, hi) + 0.5

THR = {"nmcd": thr_nmcd, "bagged": thr_bagged, "round": thr_round}

# ------------------------------------------------------------------ folds / evaluation
def folds_of(y, k=10, seed=42):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))

def nnls_w(P, y):
    w, _ = nnls(P, np.asarray(y, float)); return w / w.sum() if w.sum() > 0 else np.ones(P.shape[1]) / P.shape[1]

def crossfit(P, y, folds, lo, hi, thr="nmcd", weights="nnls"):
    """STRICT cross-fitted evaluation: for each fold k the ensemble weights (if >1 column) AND thresholds are fit only on the
    other folds' OOF predictions, then fold k is scored. Returns dict(mean, std, pooled, pred, folds=per-fold QWK)."""
    P = np.asarray(P, float); P = P[:, None] if P.ndim == 1 else P
    pred = np.zeros(len(y), int); fq = []
    for _, va in folds:
        m = np.ones(len(y), bool); m[va] = False
        w = (nnls_w(P[m], y[m]) if weights == "nnls" else np.ones(P.shape[1]) / P.shape[1]) if P.shape[1] > 1 else np.ones(1)
        s = P @ w; t = THR[thr](s[m], y[m], lo, hi); pred[va] = cut(s[va], t, lo); fq.append(qwk(y[va], pred[va], lo, hi))
    return dict(mean=float(np.mean(fq)), std=float(np.std(fq)), pooled=float(qwk(y, pred, lo, hi)), pred=pred, folds=np.array(fq))

def paired(a, b):
    """Paired comparison of two models scored on the SAME K folds: mean difference a-b and its standard error with the
    Nadeau-Bengio (2003) variance correction for overlapping training sets: var * (1/K + 1/(K-1))."""
    d = np.asarray(a, float) - np.asarray(b, float); K = len(d)
    se = float(np.std(d, ddof=1) * np.sqrt(1.0 / K + 1.0 / (K - 1))) if K > 1 else float("nan")
    return float(d.mean()), se, bool(abs(d.mean()) > 2 * se) if se == se else False

# ------------------------------------------------------------------ models
class FrankHall:
    """Ordinal (Frank & Hall, 2001): K-1 binary classifiers for P(y>k); score = lo + sum_k P(y>k) (expected value)."""
    def __init__(self, make): self.make = make
    def fit(self, X, y):
        self.cls = np.unique(y); self.ms = [self.make().fit(X, (y > k).astype(int)) for k in self.cls[:-1]]; return self
    def predict(self, X):
        return self.cls[0] + sum(m.predict_proba(X)[:, 1] for m in self.ms)

class EVClassifier:
    """Multiclass classifier scored by its expected value sum_c c * P(c|x)."""
    def __init__(self, m): self.m = m
    def fit(self, X, y): self.cls = np.unique(y); self.m.fit(X, np.searchsorted(self.cls, y)); return self
    def predict(self, X): return self.m.predict_proba(X) @ self.cls.astype(float)

class ArgmaxClassifier(EVClassifier):
    """Nominal baseline: most probable class (ignores the ordering of the labels)."""
    def predict(self, X): return self.cls[np.argmax(self.m.predict_proba(X), 1)].astype(float)

class AlcTargetMean:
    """Smoothed target mean of the (discrete) alcohol value - a one-feature lookup table."""
    def __init__(self, k=10, col="alcohol"): self.k, self.col = k, col
    def fit(self, X, y):
        g = pd.Series(y).groupby(X[self.col].values).agg(["mean", "count"]); self.gm = float(np.mean(y))
        self.map = (g["mean"] * g["count"] + self.gm * self.k) / (g["count"] + self.k); return self
    def predict(self, X):
        v = X[self.col].map(self.map); miss = v.isna()
        if miss.any():  # unseen alcohol value -> nearest seen value
            keys = self.map.index.values; v[miss] = [self.map.iloc[np.argmin(np.abs(keys - a))] for a in X[self.col][miss]]
        return v.values.astype(float)

class AlcRule:
    """Rule list: a decision tree on alcohol alone with `leaves` leaves (rule-based interpretable baseline)."""
    def __init__(self, leaves=4, col="alcohol", seed=0): self.leaves, self.col, self.seed = leaves, col, seed
    def fit(self, X, y):
        from sklearn.tree import DecisionTreeRegressor
        self.m = DecisionTreeRegressor(max_leaf_nodes=self.leaves, min_samples_leaf=100, random_state=self.seed).fit(X[[self.col]], y); return self
    def predict(self, X): return self.m.predict(X[[self.col]])
    def edges(self): t = self.m.tree_; return np.sort(t.threshold[t.feature >= 0])

class ConceptEBM:
    """Concept-Additive Explainable Boosting Machine (CA-EBM) - the intrinsically interpretable main model.
    score(x) = intercept + sum_k c_k(x),   c_k(x) = sum of the EBM terms that use ONLY features of concept k.
    Terms = one shape function per raw feature + pairwise interactions restricted to features of the SAME concept, so the
    prediction decomposes exactly into a few named concept scores (a concept bottleneck with an additive head)."""
    def __init__(self, concepts=None, pairs=True, seed=42, **p): self.concepts, self.pairs, self.seed, self.p = concepts, pairs, seed, p
    def fit(self, X, y):
        from interpret.glassbox import ExplainableBoostingRegressor
        self.feats = list(X.columns); self.cmap = concept_map(self.feats, self.concepts); ix = {f: i for i, f in enumerate(self.feats)}
        inter = [(ix[a], ix[b]) for fs in self.cmap.values() for i, a in enumerate(fs) for b in fs[i + 1:]] if self.pairs else 0
        self.m = ExplainableBoostingRegressor(interactions=inter, random_state=self.seed, n_jobs=NJ, **self.p).fit(X, np.asarray(y, float))
        self.terms = [tuple(self.feats[i] for i in tf) for tf in self.m.term_features_]
        self.term_names = [" & ".join(t) for t in self.terms]; f2c = {f: c for c, fs in self.cmap.items() for f in fs}
        assert all(len({f2c[f] for f in t}) == 1 for t in self.terms), "a term mixes concepts"
        self.term_concept = [f2c[t[0]] for t in self.terms]; self.intercept = float(np.ravel(self.m.intercept_)[0]); return self
    def predict(self, X): return self.m.predict(X[self.feats])
    def term_scores(self, X):
        X = X[self.feats]
        try: S = np.asarray(self.m.eval_terms(X), float)
        except AttributeError:  # older interpret: read the per-term contributions from the local explanations
            loc = self.m.explain_local(X); S = np.array([loc.data(i)["scores"][:len(self.terms)] for i in range(len(X))], float)
        return pd.DataFrame(S, columns=self.term_names, index=X.index)
    def concept_scores(self, X): return to_concepts(self.term_scores(X), self.term_names, self.term_concept, list(self.cmap))

def to_concepts(S, term_names, term_concept, order):
    """Sum a (rows x terms) contribution table into (rows x concepts)."""
    t2c = dict(zip(term_names, term_concept))
    return pd.DataFrame({c: S[[t for t in S.columns if t2c[t] == c]].sum(1) for c in order}, index=S.index)

def build(kind, p, feats, seed):
    """Return an unfitted estimator with fit(X,y)/predict(X) -> continuous quality score."""
    p = dict(p)
    if kind.startswith("lgb"):
        import lightgbm as lgb
        base = dict(random_state=seed, n_jobs=NJ, verbose=-1, subsample_freq=1)
        if kind == "lgb_reg": return lgb.LGBMRegressor(**base, **p)
        if kind == "lgb_mc": return EVClassifier(lgb.LGBMClassifier(**base, **p))
        if kind == "lgb_argmax": return ArgmaxClassifier(lgb.LGBMClassifier(**base, **p))
        if kind == "lgb_fh": return FrankHall(lambda: lgb.LGBMClassifier(**base, **p))
    if kind == "xgb_reg":
        import xgboost as xgb
        return xgb.XGBRegressor(random_state=seed, n_jobs=NJ, tree_method="hist", verbosity=0, **p)
    if kind == "ridge":
        from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
        return make_pipeline(StandardScaler(), Ridge(**p))
    if kind == "alc_te": return AlcTargetMean(**p)
    if kind == "alc_rule": return AlcRule(seed=seed, **p)
    if kind == "cebm": return ConceptEBM(seed=seed, **p)
    raise ValueError(kind)

def cv_model(spec, X, y, Xte, folds, seed=42):
    """spec = dict(kind, params, feats). OOF + averaged test prediction. Fold k uses seed+k."""
    f = spec.get("feats") or list(X.columns); A, T = X[f], Xte[f]
    oof = np.zeros(len(y)); te = np.zeros(len(T))
    for k, (tr, va) in enumerate(folds):
        m = build(spec["kind"], spec.get("params", {}), f, seed + k).fit(A.iloc[tr], y[tr])
        oof[va] = m.predict(A.iloc[va]); te += m.predict(T) / len(folds)
    return oof, te

def cv_concept(params, X, y, Xte, folds, seed=42):
    """10-fold CV of the CA-EBM that also keeps every out-of-fold TERM contribution, so explanations and concept
    knock-out ablations use only models that never saw the explained row."""
    oof = np.zeros(len(y)); te = np.zeros(len(Xte)); S = None; ST = None; icpt = np.zeros(len(y)); it = 0.0; meta = None
    for k, (tr, va) in enumerate(folds):
        m = build("cebm", params, list(X.columns), seed + k).fit(X.iloc[tr], y[tr])
        if S is None:
            S = pd.DataFrame(0.0, index=X.index, columns=m.term_names); ST = pd.DataFrame(0.0, index=Xte.index, columns=m.term_names)
            meta = dict(term_names=m.term_names, term_concept=m.term_concept, concepts=list(m.cmap), cmap=m.cmap)
        assert m.term_names == meta["term_names"], "term order changed between folds"
        oof[va] = m.predict(X.iloc[va]); te += m.predict(Xte) / len(folds)
        S.iloc[va] = m.term_scores(X.iloc[va]).values; ST += m.term_scores(Xte).values / len(folds); icpt[va] = m.intercept; it += m.intercept / len(folds)
    resid = float(np.abs(icpt + S.sum(1).values - oof).max())  # additivity check: score == intercept + sum of terms
    return dict(oof=oof, test=te, terms=S, test_terms=ST, intercept=icpt, test_intercept=it, additivity_resid=resid, **meta)
