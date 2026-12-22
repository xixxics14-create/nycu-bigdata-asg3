"""ASG3 v4 - one-command, reproducible pipeline (competition files ONLY; no external data).
    python run_v4.py --train data/train.csv --test data/test.csv [--sample data/sample_submission.csv] --out outputs_v4
MAIN model (intrinsic interpretability): Concept-Additive EBM (CA-EBM) on the 11 raw features - one shape function per feature plus
pairwise terms only inside a domain concept, so score = intercept + sum of 4 concept scores - followed by QWK-optimised cut-points.
COMPARISON model (post-hoc explainability): NNLS ensemble of LightGBM-Huber, XGBoost and an alcohol target-mean lookup, explained
with exact TreeSHAP of the WHOLE ensemble (Shapley values are linear in the model, so ensemble SHAP = weighted sum of member SHAP).
Final submission = CA-EBM unless the ensemble is better by more than 2 corrected standard errors on the same folds.
All evaluation numbers are STRICTLY cross-fitted (weights + cut-points fit on the other folds)."""
import argparse, glob, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from v4lib import *

SEED = 42
LGBH = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=200, reg_lambda=10, subsample=0.8, colsample_bytree=0.8)
XGBH = dict(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=100, reg_lambda=30, subsample=0.8, colsample_bytree=0.8)
LGB_HUBER = dict(kind="lgb_reg", params=dict(LGBH, objective="huber", alpha=1.0))
ENSEMBLE = {"lgb_huber": LGB_HUBER, "xgb_reg": dict(kind="xgb_reg", params=XGBH), "alc_te": dict(kind="alc_te", params=dict(k=10))}
CEBM = dict(outer_bags=8, max_rounds=2000, learning_rate=0.01, min_samples_leaf=50)
CCOL = {"alcohol_body": "#7a1f3d", "acidity": "#2a7f9e", "preservatives": "#c98a1b", "sweet_salt": "#5b8c3a", "other": "#777777"}
GREY = "#8a8a8a"

def ensure(p): p.mkdir(parents=True, exist_ok=True); return p
def md(df):
    cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out) + "\n"
def R(r): return dict(qwk_mean=round(r["mean"], 4), qwk_std=round(r["std"], 4), qwk_pooled=round(r["pooled"], 4))

class Ablation:
    """Collects rows; `ref` gives a paired fold-wise comparison (delta, corrected SE, |delta| > 2 SE)."""
    def __init__(self): self.rows, self.f = [], {}
    def add(self, step, desc, r, ref=None):
        d = dict(step=step, description=desc, **R(r), vs="", delta="", se="", beyond_2se="")
        if ref in self.f:
            dm, se, sig = paired(r["folds"], self.f[ref]); d.update(vs=ref, delta=round(dm, 4), se=round(se, 4), beyond_2se="yes" if sig else "no")
        self.f[step] = r["folds"]; self.rows.append(d); print(f"[abl] {step}: {d['qwk_mean']}", flush=True)
    def table(self): return pd.DataFrame(self.rows)

# ------------------------------------------------------------------ preliminary analysis
def eda(X, y, Xte, F, T):
    ys = pd.Series(y); vc = ys.value_counts().sort_index()
    pd.DataFrame({"count": vc, "pct": (100 * vc / len(y)).round(2)}).to_csv(T / "class_distribution.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2)); ax.bar(vc.index, vc.values, color="#7a1f3d")
    for k, v in vc.items(): ax.text(k, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("quality"); ax.set_ylabel("count"); ax.set_title("Train label distribution"); fig.tight_layout(); fig.savefig(F / "class_distribution.png", dpi=150); plt.close(fig)
    st = X.describe().T; st["skew"] = X.skew(); st["nunique"] = X.nunique(); st["spearman_q"] = [X[c].corr(ys, method="spearman") for c in X]
    st.round(4).to_csv(T / "feature_stats.csv")
    df = X.copy(); df["quality"] = y; cm = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm))); ax.set_yticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=90, fontsize=7); ax.set_yticklabels(cm.columns, fontsize=7)
    for i in range(len(cm)):
        for j in range(len(cm)): ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, shrink=.8); ax.set_title("Spearman correlation (train, 11 raw features)"); fig.tight_layout(); fig.savefig(F / "correlation_heatmap.png", dpi=150); plt.close(fig)
    g = df.groupby("alcohol").quality.agg(["mean", "count"]); g = g[g["count"] >= 20]
    fig, ax = plt.subplots(figsize=(5.5, 3.2)); ax.scatter(g.index, g["mean"], s=np.sqrt(g["count"]) * 3, color="#7a1f3d")
    ax.set_xlabel("alcohol (% vol)"); ax.set_ylabel("mean quality"); ax.set_title("Mean quality per alcohol value (n>=20)"); fig.tight_layout(); fig.savefig(F / "alcohol_vs_quality.png", dpi=150); plt.close(fig)
    # alcohol integer bands (the step structure visible in the plot above)
    df.assign(alcohol_floor=np.floor(df.alcohol).astype(int)).groupby("alcohol_floor").quality.agg(["count", "mean", "std"]).round(3).to_csv(T / "alcohol_bins.csv")
    # are the v3 ratio features new information or copies of their numerator?
    Xr = add_ratio_features(X, list(RATIOS))
    pd.DataFrame([dict(ratio_feature=n, numerator=a, denominator=b, spearman_with_numerator=round(Xr[n].corr(X[a], method="spearman"), 4),
                       spearman_with_quality=round(Xr[n].corr(ys, method="spearman"), 4), numerator_spearman_with_quality=round(X[a].corr(ys, method="spearman"), 4))
                  for n, (a, b) in RATIOS.items()]).to_csv(T / "ratio_feature_check.csv", index=False)
    # adversarial validation (train vs test)
    import lightgbm as lgb; from sklearn.metrics import roc_auc_score
    A = pd.concat([X, Xte], ignore_index=True); b = np.r_[np.zeros(len(X)), np.ones(len(Xte))]; auc = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(A, b):
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, n_jobs=NJ, verbose=-1, random_state=SEED).fit(A.iloc[tr], b[tr]); auc.append(roc_auc_score(b[va], m.predict_proba(A.iloc[va])[:, 1]))
    return dict(adversarial_auc=round(float(np.mean(auc)), 4), class_counts={int(k): int(v) for k, v in vc.items()})

def write_sub(path, ids, pred, sample, lo, hi):
    id_col, tgt = (list(pd.read_csv(sample, nrows=1).columns)[:2] if sample else ["id", "quality"])
    sub = pd.DataFrame({id_col: ids, tgt: np.clip(pred, lo, hi).astype(int)}); sub.to_csv(path, index=False)
    if sample:
        s = pd.read_csv(sample)
        assert list(s.columns) == list(sub.columns) and len(s) == len(sub) and (s[id_col].values == sub[id_col].values).all(), "submission/sample mismatch"
    assert sub[tgt].dtype.kind == "i" and sub.notna().all().all() and sub[id_col].is_unique
    return sub

# ------------------------------------------------------------------ post-hoc: exact SHAP of the whole ensemble
def ensemble_shap(X, y, folds, w):
    """Out-of-fold TreeSHAP of the NNLS ensemble (seed-0 fold models). phi = sum_m w_m * phi_m (linearity of Shapley values);
    the alcohol lookup depends on one feature only, so its Shapley value is f(alcohol) - E[f]. Returns phi, base, score, max residual."""
    import xgboost as xgb
    feats = list(X.columns); ja = feats.index("alcohol"); n = len(y); phi = np.zeros((n, len(feats))); base = np.zeros(n); score = np.zeros(n)
    for k, (tr, va) in enumerate(folds):
        Xt, Xv = X.iloc[tr], X.iloc[va]
        for wm, (name, spec) in zip(w, ENSEMBLE.items()):
            m = build(spec["kind"], spec["params"], feats, SEED + k).fit(Xt, y[tr]); p = m.predict(Xv)
            if name == "lgb_huber": c = m.predict(Xv, pred_contrib=True)
            elif name == "xgb_reg": c = m.get_booster().predict(xgb.DMatrix(Xv), pred_contribs=True)
            else:
                b0 = float(m.predict(Xt).mean()); c = np.zeros((len(va), len(feats) + 1)); c[:, ja] = p - b0; c[:, -1] = b0
            phi[va] += wm * c[:, :-1]; base[va] += wm * c[:, -1]; score[va] += wm * p
    return phi, base, score, float(np.abs(base + phi.sum(1) - score).max())

# ------------------------------------------------------------------ figures
def barh(ax, names, vals, colors, title, top=10):
    vals = np.asarray(vals, float); o = np.argsort(np.abs(vals))[::-1][:top][::-1]
    ax.barh([names[i] for i in o], vals[o], color=[colors[i] for i in o]); ax.axvline(0, color="grey", lw=.6)
    ax.set_title(title, fontsize=8); ax.tick_params(labelsize=7)

def framework_fig(cmap, cimp, icpt, thr, lo, hi, path):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11.5, 5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    def box(x, y, w, h, txt, fc, fs=7.5, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.01", fc=fc, ec="none")); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc)
    def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=0.8))
    nf = sum(len(v) for v in cmap.values()); gap = 0.6; hs = 0.84 / (nf + gap * (len(cmap) - 1)); ytop = 0.90; sx, sy, sw, sh = 0.60, 0.38, 0.15, 0.22
    for c, fs in cmap.items():
        y0 = ytop
        for f in fs: box(0.02, ytop - hs * 0.86, 0.19, hs * 0.86, f, CCOL.get(c, GREY)); ytop -= hs
        yc = (y0 + ytop) / 2; ch = max(hs * 1.7, (y0 - ytop) * 0.8)
        box(0.31, yc - ch / 2, 0.21, ch, f"concept: {c}\nmean |score| = {cimp[c]:.3f}", CCOL.get(c, GREY))
        for i in range(len(fs)): arrow(0.212, y0 - hs * (i + 0.43), 0.308, yc)
        arrow(0.522, yc, sx - 0.002, sy + sh / 2); ytop -= hs * gap
    box(sx, sy, sw, sh, f"latent score\ns = {icpt:.2f} + sum of\nconcept scores", "#333333")
    K = hi - lo + 1; lh = 0.84 / K; t = [-np.inf] + list(thr) + [np.inf]
    for j in range(K):
        a, b = t[j], t[j + 1]; rng = f"s < {b:.2f}" if j == 0 else (f"s >= {a:.2f}" if j == K - 1 else f"{a:.2f} <= s < {b:.2f}")
        yy = 0.90 - lh * (K - j); box(0.83, yy, 0.15, lh * 0.84, f"{rng}  ->  quality {lo + j}", "#e9e4ea", fs=7, tc="#222222"); arrow(sx + sw + 0.002, sy + sh / 2, 0.828, yy + lh * 0.42)
    for x, s_ in [(0.115, "11 raw features"), (0.415, "concept scores (bottleneck)\nshape functions + within-concept pairs"), (0.675, "additive head"), (0.905, "QWK-optimised cut-points")]:
        ax.text(x, 0.97, s_, ha="center", va="center", fontsize=8.5, fontweight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ explanations (intrinsic + post-hoc)
def explain(X, y, folds, lo, hi, cvc, r_c, thr_c, w, r_e, s_final, thr_final, final_name, F, T):
    feats = list(X.columns); out = {}
    phi, base, s0, resid = ensemble_shap(X, y, folds, w); out["ensemble_shap_additivity_resid"] = resid
    shap_imp = pd.Series(np.abs(phi).mean(0), index=feats).sort_values(ascending=False); shap_imp.rename("mean_abs_shap").round(5).to_csv(T / "shap_importance.csv")
    try:
        import shap
        idx = np.sort(np.random.default_rng(SEED).choice(len(y), min(4000, len(y)), replace=False))
        plt.figure(); shap.summary_plot(phi[idx], X.iloc[idx], show=False, max_display=len(feats)); plt.title("Out-of-fold SHAP of the whole NNLS ensemble", fontsize=9); plt.savefig(F / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")
    except Exception as e: print("[info] shap beeswarm skipped:", repr(e)[:100])
    fig, ax = plt.subplots(figsize=(5.5, 3.6)); barh(ax, list(shap_imp.index), shap_imp.values, ["#444444"] * len(feats), "Ensemble: mean |SHAP| per feature", top=len(feats)); fig.tight_layout(); fig.savefig(F / "shap_bar.png", dpi=150); plt.close(fig)
    ja = feats.index("alcohol"); fig, ax = plt.subplots(figsize=(5.5, 3.4)); ax.scatter(X.alcohol, phi[:, ja], s=3, alpha=.25, color="#7a1f3d")
    ax.axhline(0, color="grey", lw=.6); ax.set_xlabel("alcohol (% vol)"); ax.set_ylabel("SHAP value of alcohol"); ax.set_title("Ensemble: SHAP dependence of alcohol (out-of-fold)", fontsize=9); fig.tight_layout(); fig.savefig(F / "shap_dependence_alcohol.png", dpi=150); plt.close(fig)
    # threshold visual for the submitted model
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for q in sorted(np.unique(y)): ax.hist(s_final[y == q], bins=60, alpha=.5, density=True, label=f"q={q}")
    for t in thr_final: ax.axvline(t, color="k", lw=.8, ls="--")
    ax.set_xlabel(f"{final_name} out-of-fold score"); ax.set_xlim(min(thr_final[0], s_final.min()) - 0.1, s_final.max() + 0.1); ax.legend(fontsize=6); ax.set_title("OOF scores by true class with the final cut-points", fontsize=9); fig.tight_layout(); fig.savefig(F / "oof_scores_thresholds.png", dpi=150); plt.close(fig)
    yp = r_c["pred"] if cvc else r_e["pred"]; sc = cvc["oof"] if cvc else s0  # cases come from the primary model's cross-fitted predictions
    cases = {}
    hi_ok = np.where((y >= 7) & (yp == y))[0]; cases["A_correct_high_quality"] = int(hi_ok[np.argmax(sc[hi_ok])]) if len(hi_ok) else None
    lo_ok = np.where((y == 5) & (yp == 5))[0]; cases["B_correct_low_quality"] = int(lo_ok[np.argmin(sc[lo_ok])]) if len(lo_ok) else None
    cases["C_largest_error"] = int(np.argmax(np.abs(yp - y) * 10 + np.abs(sc - y)))
    if cvc:
        S, tn, tc, order, cmap = cvc["terms"], cvc["term_names"], cvc["term_concept"], cvc["concepts"], cvc["cmap"]; C = to_concepts(S, tn, tc, order)
        cimp = C.abs().mean().round(5); timp = S.abs().mean().sort_values(ascending=False)
        cimp.rename("mean_abs_concept_score").to_csv(T / "concept_importance.csv")
        pd.DataFrame({"term": timp.index, "concept": [dict(zip(tn, tc))[t] for t in timp.index], "importance": timp.values.round(5)}).to_csv(T / "term_importance.csv", index=False)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
        barh(axs[0], order, cimp.values, [CCOL.get(c, GREY) for c in order], "CA-EBM: mean |concept score| (out-of-fold)")
        barh(axs[1], tn, S.abs().mean().values, [CCOL.get(c, GREY) for c in tc], "CA-EBM: mean |term contribution| (top 12, colour = concept)", top=12)
        fig.tight_layout(); fig.savefig(F / "cebm_concepts_terms.png", dpi=150); plt.close(fig)
        # intrinsic vs post-hoc agreement on per-feature importance (pair terms split equally between their two features)
        fi = pd.Series(0.0, index=feats)
        for t in tn:
            for f in t.split(" & "): fi[f] += S[t].abs().mean() / len(t.split(" & "))
        ag = pd.DataFrame({"cebm_importance": fi.round(5), "ensemble_mean_abs_shap": shap_imp.reindex(feats).round(5)}); ag["cebm_rank"] = ag.cebm_importance.rank(ascending=False).astype(int); ag["shap_rank"] = ag.ensemble_mean_abs_shap.rank(ascending=False).astype(int)
        ag.sort_values("cebm_importance", ascending=False).to_csv(T / "importance_agreement.csv"); out["importance_spearman_cebm_vs_shap"] = round(float(ag.cebm_importance.corr(ag.ensemble_mean_abs_shap, method="spearman")), 4)
        a2 = ag.sort_values("cebm_importance"); yy = np.arange(len(a2)); fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(yy + .2, a2.cebm_importance / a2.cebm_importance.sum(), .4, label="CA-EBM (intrinsic)", color="#7a1f3d"); ax.barh(yy - .2, a2.ensemble_mean_abs_shap / a2.ensemble_mean_abs_shap.sum(), .4, label="ensemble SHAP (post-hoc)", color="#444444")
        ax.set_yticks(yy); ax.set_yticklabels(a2.index, fontsize=7); ax.set_xlabel("share of total importance"); ax.legend(fontsize=7); ax.set_title(f"Intrinsic vs post-hoc feature importance (Spearman = {out['importance_spearman_cebm_vs_shap']})", fontsize=9); fig.tight_layout(); fig.savefig(F / "importance_agreement.png", dpi=150); plt.close(fig)
        # full-data CA-EBM: shape functions with bagging error bands, and the framework figure
        ebm = build("cebm", CEBM_RUN, feats, SEED).fit(X, y); g = ebm.m.explain_global(); gd = g.data(); names = list(gd["names"])
        uni = [t for t in timp.index if " & " not in t][:6]; fig, axs = plt.subplots(2, 3, figsize=(11, 6))
        for ax, t in zip(axs.ravel(), uni):
            d = g.data(names.index(t)); xs = np.asarray(d["names"], float); s_ = np.asarray(d["scores"], float)
            lb = np.asarray(d.get("lower_bounds", s_), float); ub = np.asarray(d.get("upper_bounds", s_), float); col = CCOL.get(dict(zip(tn, tc))[t], GREY)
            if len(xs) == len(s_) + 1:
                ax.step(xs, np.append(s_, s_[-1]), where="post", color=col); ax.fill_between(xs, np.append(lb, lb[-1]), np.append(ub, ub[-1]), step="post", alpha=.2, color=col)
            ax.axhline(0, color="grey", lw=.5); ax.set_title(f"{t}  [{dict(zip(tn, tc))[t]}]", fontsize=9); ax.set_ylabel("contribution to quality score", fontsize=7)
        fig.suptitle("CA-EBM shape functions (full-data fit; band = bagging error bar)", fontsize=10); fig.tight_layout(); fig.savefig(F / "cebm_shape_functions.png", dpi=150); plt.close(fig)
        framework_fig(cmap, ebm.concept_scores(X).abs().mean(), ebm.intercept, thr_c, lo, hi, F / "framework.png")
    rows = []
    for name, i in cases.items():
        if i is None: continue
        x = X.iloc[i]; lab = [f"{f} = {x[f]:g}" for f in feats]; r = dict(case=name, row=i, true=int(y[i]), alcohol=float(x.alcohol))
        fig, axs = plt.subplots(1, 3 if cvc else 1, figsize=(15 if cvc else 5.5, 3.6)); axs = np.atleast_1d(axs)
        if cvc:
            c = C.iloc[i]; s = S.iloc[i]; r.update(cebm_score=round(float(cvc["oof"][i]), 3), cebm_pred=int(r_c["pred"][i]), cebm_intercept=round(float(cvc["intercept"][i]), 3), **{f"concept_{k}": round(float(v), 3) for k, v in c.items()})
            barh(axs[0], order, c.values, [CCOL.get(k, GREY) for k in order], f"(a) CA-EBM concept scores: {cvc['intercept'][i]:.2f} {c.sum():+.2f} = {cvc['oof'][i]:.2f} -> quality {r_c['pred'][i]}")
            tl = [" & ".join(f"{f} = {x[f]:g}" if " & " not in t else f for f in t.split(" & ")) for t in tn]
            barh(axs[1], tl, s.values, [CCOL.get(k, GREY) for k in tc], "(b) CA-EBM term contributions (top 10, colour = concept)")
            o = s.sort_values(); r.update(cebm_top_up=", ".join(f"{k}({v:+.3f})" for k, v in o[::-1][:3].items()), cebm_top_down=", ".join(f"{k}({v:+.3f})" for k, v in o[:3].items()))
        barh(axs[-1], lab, phi[i], ["#444444"] * len(feats), f"({'c' if cvc else 'a'}) post-hoc ensemble SHAP: {base[i]:.2f} {phi[i].sum():+.2f} = {s0[i]:.2f} -> quality {r_e['pred'][i]}")
        o = pd.Series(phi[i], index=feats).sort_values(); r.update(ens_score_seed0=round(float(s0[i]), 3), ens_pred=int(r_e["pred"][i]), shap_top_up=", ".join(f"{k}({v:+.3f})" for k, v in o[::-1][:3].items()), shap_top_down=", ".join(f"{k}({v:+.3f})" for k, v in o[:3].items()))
        fig.suptitle(f"Case {name[0]} ({name[2:].replace('_', ' ')}): train row {i}, true quality {y[i]} - explained by fold models that never saw this row", fontsize=9)
        fig.tight_layout(); fig.savefig(F / f"case_{name}.png", dpi=150); plt.close(fig); rows.append(r)
    pd.DataFrame(rows).to_csv(T / "case_studies.csv", index=False); out["cases"] = rows
    return out

CEBM_RUN = dict(CEBM)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True); ap.add_argument("--sample", default=None)
    ap.add_argument("--out", default="outputs_v4"); ap.add_argument("--folds", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--skip-ebm", action="store_true"); ap.add_argument("--skip-explain", action="store_true"); ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--ebm-bags", type=int, default=CEBM["outer_bags"]); ap.add_argument("--ebm-rounds", type=int, default=CEBM["max_rounds"])
    a = ap.parse_args(); t0 = time.time(); CEBM_RUN.update(outer_bags=a.ebm_bags, max_rounds=a.ebm_rounds)
    if a.sample is None:
        c = sorted(glob.glob(str(Path(a.train).parent / "sample_submission*.csv"))); a.sample = c[0] if c else None
    O = Path(a.out); F, T, S, A = ensure(O / "figures"), ensure(O / "tables"), ensure(O / "submissions"), ensure(O / "artifacts")
    X, y, Xte, ids, feats = load(a.train, a.test); lo, hi = int(y.min()), int(y.max()); folds = folds_of(y, a.folds, SEED); K = len(folds)
    have_ebm = not a.skip_ebm
    if have_ebm:
        try: import interpret  # noqa
        except Exception: have_ebm = False; print("[WARN] interpret not installed -> CA-EBM skipped, the ensemble becomes the submission")
    info = eda(X, y, Xte, F, T); print("[eda]", info, f"{time.time() - t0:.0f}s", flush=True)
    # ---- (1) MAIN: Concept-Additive EBM (intrinsic)
    cvc = r_c = thr_c = None; models = []
    if have_ebm:
        t = time.time(); cvc = cv_concept(dict(CEBM_RUN, pairs=True), X, y, Xte, folds, SEED); r_c = crossfit(cvc["oof"], y, folds, lo, hi); thr_c = thr_nmcd(cvc["oof"], y, lo, hi)
        models.append(dict(model="CA-EBM (intrinsic, MAIN)", **R(r_c), fit_secs=round(time.time() - t, 1))); print(f"[cv] ca_ebm: {time.time() - t:.0f}s  additivity residual {cvc['additivity_resid']:.2e}", flush=True)
        write_sub(S / "sub_v4_concept_ebm.csv", ids, cut(cvc["test"], thr_c, lo), a.sample, lo, hi)
        np.savez(A / "cebm_scores.npz", oof=cvc["oof"], test=cvc["test"]); cvc["terms"].to_csv(A / "cebm_oof_terms.csv.gz", index=False, float_format="%.5f")
    # ---- (2) COMPARISON: NNLS ensemble (multi-seed: seed s uses its own fold split, OOF stays valid)
    oof, oof0, tst = {}, {}, {}
    for n, spec in ENSEMBLE.items():
        t = time.time(); oo, tt = [], []
        for s in range(a.n_seeds):
            sd = SEED + 1000 * s; o_, t_ = cv_model(spec, X, y, Xte, folds if s == 0 else folds_of(y, a.folds, sd), sd); oo.append(o_); tt.append(t_)
        oof[n], oof0[n], tst[n] = np.mean(oo, 0), oo[0], np.mean(tt, 0)
        models.append(dict(model=f"{n} (seed 0)", **R(crossfit(oof0[n], y, folds, lo, hi)), fit_secs=round(time.time() - t, 1))); print(f"[cv] {n}: {time.time() - t:.0f}s", flush=True)
    names = list(ENSEMBLE); P = np.column_stack([oof[n] for n in names]); P0 = np.column_stack([oof0[n] for n in names]); PT = np.column_stack([tst[n] for n in names])
    r_e = crossfit(P, y, folds, lo, hi); r_e0 = crossfit(P0, y, folds, lo, hi); w = nnls_w(P, y); s_oof = P @ w; s_te = PT @ w; thr_e = thr_nmcd(s_oof, y, lo, hi)
    models.append(dict(model=f"NNLS ensemble, {a.n_seeds} seed(s) (post-hoc SHAP)", **R(r_e), fit_secs=""))
    write_sub(S / "sub_v4_ensemble.csv", ids, cut(s_te, thr_e, lo), a.sample, lo, hi)
    np.savez(A / "ensemble_scores.npz", oof=s_oof, test=s_te, **{f"oof_{n}": oof[n] for n in names}, **{f"test_{n}": tst[n] for n in names})
    # ---- (3) pre-registered choice: keep the glass-box model unless the black-box ensemble is better by > 2 corrected SE
    if have_ebm:
        dm, se, sig = paired(r_e["folds"], r_c["folds"]); final = "ensemble" if (sig and dm > 0) else "concept_ebm"
        decision = dict(rule="submit CA-EBM unless ensemble - CA-EBM > 2 SE (paired folds, Nadeau-Bengio correction)", ensemble_minus_cebm=round(dm, 4), se=round(se, 4), final=final)
    else: final = "ensemble"; decision = dict(rule="CA-EBM unavailable (interpret missing or --skip-ebm)", final=final)
    s_fin, t_fin, thr_fin, r_fin = (cvc["oof"], cvc["test"], thr_c, r_c) if final == "concept_ebm" else (s_oof, s_te, thr_e, r_e)
    sub = write_sub(S / "sub_v4_final.csv", ids, cut(t_fin, thr_fin, lo), a.sample, lo, hi); dist = sub.iloc[:, 1].value_counts().sort_index()
    mt = pd.DataFrame(models); mt.to_csv(T / "models_v4.csv", index=False); (T / "models_v4.md").write_text(md(mt)); print(md(mt)); print("[decision]", decision, "| pred dist:", dist.to_dict(), flush=True)
    # ---- (4) ablation: every row uses the SAME folds, 1 seed, cross-fitted cut-points; deltas are paired with a corrected SE
    if not a.skip_ablation:
        ab = Ablation(); cf = lambda spec, thr="nmcd", XX=X, XT=Xte: crossfit(cv_model(spec, XX, y, XT, folds)[0], y, folds, lo, hi, thr=thr)
        ridge = cv_model(dict(kind="ridge", params=dict(alpha=1.0)), X, y, Xte, folds)[0]
        ab.add("S0", "Majority class", dict(mean=0.0, std=0.0, pooled=0.0, folds=np.zeros(K)))
        ab.add("S1", "Ridge (11 raw features), plain rounding", crossfit(ridge, y, folds, lo, hi, thr="round"), "S0")
        ab.add("S2", "Ridge + QWK-optimised cut-points", crossfit(ridge, y, folds, lo, hi), "S1")
        ab.add("O1", "LightGBM multiclass, argmax (nominal: ignores label order)", cf(dict(kind="lgb_argmax", params=LGBH), "round"))
        ab.add("O2", "LightGBM multiclass, expected value + cut-points", cf(dict(kind="lgb_mc", params=LGBH)), "O1")
        ab.add("O3", "LightGBM Frank-Hall cumulative ordinal + cut-points", cf(dict(kind="lgb_fh", params=LGBH)), "O2")
        ab.add("R1", "LightGBM regression, default capacity (31 leaves, 700 trees) + cut-points", cf(dict(kind="lgb_reg", params=dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0))), "O3")
        ab.add("R2", "+ heavy regularisation (7 leaves, depth 3, min_child 200, lambda 10)", cf(dict(kind="lgb_reg", params=LGBH)), "R1")
        ab.add("R3", "+ Huber objective (= ensemble member lgb_huber, seed 0)", crossfit(oof0["lgb_huber"], y, folds, lo, hi), "R2")
        ab.add("F1", "R3 with alcohol only", cf(dict(LGB_HUBER, feats=["alcohol"])), "R3")
        ab.add("F2", "Rule list: 4-leaf decision tree on alcohol only", cf(dict(kind="alc_rule", params=dict(leaves=4))), "R3")
        r3n = [n for n in RATIOS if n != "alcohol_density"]
        ab.add("F3", "R3 + 3 ratio features (SO2, acidity, alcohol/sugar)", cf(LGB_HUBER, XX=add_ratio_features(X, r3n), XT=add_ratio_features(Xte, r3n)), "R3")
        ab.add("F4", "R3 + 4 ratio features (v3 feature set, incl. alcohol/density)", cf(LGB_HUBER, XX=add_ratio_features(X, list(RATIOS)), XT=add_ratio_features(Xte, list(RATIOS))), "R3")
        ab.add("M1", "LightGBM-Huber stumps (depth 1: purely additive, no interactions)", cf(dict(kind="lgb_reg", params=dict(LGBH, objective="huber", alpha=1.0, max_depth=1, num_leaves=2))), "R3")
        if have_ebm:
            ab.add("M2", "CA-EBM without pair terms (pure GAM)", cf(dict(kind="cebm", params=dict(CEBM_RUN, pairs=False))), "R3")
            ab.add("M3", "CA-EBM: + within-concept pair terms (MAIN, intrinsic)", r_c, "M2")
            C = to_concepts(cvc["terms"], cvc["term_names"], cvc["term_concept"], cvc["concepts"]); base = cvc["oof"]
            for i, c in enumerate(cvc["concepts"]): ab.add(f"C{i + 1}", f"M3 with concept '{c}' knocked out (its score removed)", crossfit(base - C[c].values, y, folds, lo, hi), "M3")
            ab.add("T1", "M3 with plain rounding instead of QWK cut-points", crossfit(base, y, folds, lo, hi, thr="round"), "M3")
            ab.add("T2", "M3 with bootstrap-bagged cut-points", crossfit(base, y, folds, lo, hi, thr="bagged"), "M3")
        ab.add("E1", "NNLS ensemble (LGB-Huber + XGB + alcohol lookup), seed 0", r_e0, "M3" if have_ebm else "R3")
        if a.n_seeds > 1: ab.add("E2", f"NNLS ensemble, {a.n_seeds} seeds averaged", r_e, "E1")
        abt = ab.table(); abt.to_csv(T / "ablation_v4.csv", index=False); (T / "ablation_v4.md").write_text(md(abt)); print(md(abt))
        rule = build("alc_rule", dict(leaves=4), feats, SEED).fit(X, y); e = np.r_[-np.inf, rule.edges(), np.inf]; pr = rule.predict(X)
        pd.DataFrame([dict(rule=f"{e[j]:.2f} <= alcohol < {e[j + 1]:.2f}", n=int(((X.alcohol >= e[j]) & (X.alcohol < e[j + 1])).sum()), mean_quality=round(float(pr[(X.alcohol >= e[j]) & (X.alcohol < e[j + 1])].mean()), 3)) for j in range(len(e) - 1)]).to_csv(T / "alcohol_rule.csv", index=False)
    ex = {}
    if not a.skip_explain:
        t = time.time(); ex = explain(X, y, folds, lo, hi, cvc, r_c, thr_c, w, r_e, s_fin, thr_fin, "CA-EBM" if final == "concept_ebm" else "ensemble", F, T); print(f"[explain] {time.time() - t:.0f}s", flush=True)
    meta = dict(version="v4", features=feats, n_features=len(feats), label_range=[lo, hi], final_model=final, decision=decision,
                cv=dict(folds=a.folds, seed=SEED, qwk_mean=round(r_fin["mean"], 4), qwk_std=round(r_fin["std"], 4), qwk_pooled=round(r_fin["pooled"], 4)),
                concept_ebm=(dict(**R(r_c), thresholds=[round(float(t), 4) for t in thr_c], concepts=cvc["cmap"], n_terms=len(cvc["term_names"]), params=CEBM_RUN, additivity_resid=cvc["additivity_resid"]) if have_ebm else None),
                ensemble=dict(**R(r_e), n_seeds=a.n_seeds, members=names, weights={n: round(float(v), 4) for n, v in zip(names, w)}, thresholds=[round(float(t), 4) for t in thr_e]),
                pred_distribution={int(k): int(v) for k, v in dist.items()}, eda=info, explain={k: v for k, v in ex.items() if k != "cases"}, runtime_s=round(time.time() - t0, 1))
    (A / "final_v4.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1)); print(f"ALL DONE in {time.time() - t0:.0f}s -> {O}")

if __name__ == "__main__": main()
