"""Report figures. Every number drawn comes from the competition data, the v4 pipeline outputs (outputs_v4/) or report_rows.csv."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
V4, D, OUT, FIG = sys.argv[1:5]; sys.path.insert(0, V4)
from v4lib import load, build, concept_map, CONCEPTS
X, y, Xte, ids, feats = load(f"{D}/train.csv", f"{D}/test.csv")
INK, INK2, GRID, SURF = "#191919", "#666666", "#e5e5e5", "#ffffff"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"          # default categorical slots 1-4, in order
CC = {"alcohol_body": S1, "acidity": S2, "preservatives": S3, "sweet_salt": S4}
CN = {"alcohol_body": "Alcohol & body", "acidity": "Acidity", "preservatives": "Preservatives", "sweet_salt": "Sweetness & salt"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False, "savefig.dpi": 300, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
meta = json.load(open(f"{OUT}/artifacts/final_v4.json")); thr = np.array(meta["concept_ebm"]["thresholds"])
R = pd.read_csv(f"{OUT}/tables/report_rows.csv").set_index("key")
def save(fig, name): fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", facecolor=SURF); plt.close(fig)

# ---------------- Fig 1: preliminary analysis
# Shows: Fig 1, three panels: (a) label counts 3-8, (b) mean quality per alcohol value with integer-band means, (c) Spearman of each feature with quality.
fig, ax = plt.subplots(1, 3, figsize=(6.7, 2.3), gridspec_kw=dict(width_ratios=[0.95, 1.3, 1.0], wspace=0.5))
vc = pd.Series(y).value_counts().sort_index(); a = ax[0]
a.bar(vc.index, vc.values, width=0.62, color=S1, zorder=2); a.set_xlabel("quality"); a.set_ylabel("train rows"); a.set_xticks(vc.index); a.grid(axis="x", visible=False)
for k, v in vc.items(): a.text(k, v + 90, f"{100 * v / len(y):.0f}%" if v > 1000 else f"{100 * v / len(y):.1f}", ha="center", va="bottom", fontsize=6, color=INK2)
a.set_ylim(0, vc.max() * 1.15); a.set_title("(a) Label distribution")
g = pd.DataFrame({"a": X.alcohol, "q": y}).groupby("a").q.agg(["mean", "count"]); g = g[g["count"] >= 20]; a = ax[1]
a.scatter(g.index, g["mean"], s=np.sqrt(g["count"]) * 1.6, color=S1, alpha=0.85, lw=0, zorder=3, label="per alcohol value (n ≥ 20)")
band = np.floor(X.alcohol.values + 1e-9).astype(int); bm = pd.Series(y).groupby(band).mean()
for b in (9, 10, 11, 12):
    a.plot([b, b + 0.95], [bm[b]] * 2, color=S2, lw=2, solid_capstyle="round", zorder=4, label="integer-band mean" if b == 9 else None)
a.set_xlim(8.8, 13.1); a.set_xlabel("alcohol (% vol)"); a.set_ylabel("mean quality"); a.set_title("(b) Mean quality per alcohol value"); a.legend(loc="upper left", fontsize=6.3, handletextpad=0.3, borderaxespad=0.1)
sp = pd.Series({c: X[c].corr(pd.Series(y), method="spearman") for c in feats}).sort_values(); a = ax[2]
SHORT = {"free_sulfur_dioxide": "free SO$_2$", "total_sulfur_dioxide": "total SO$_2$", "volatile_acidity": "volatile acidity", "residual_sugar": "residual sugar"}
a.barh([SHORT.get(c, c.replace("_", " ")) for c in sp.index], sp.values, height=0.62, color=S1, zorder=2); a.axvline(0, color="#9e9e9e", lw=0.6); a.grid(axis="y", visible=False)
a.set_xlabel("Spearman ρ with quality"); a.set_title("(c) Correlation with quality"); a.tick_params(axis="y", labelsize=6.8)
save(fig, "fig1_eda")

# ---------------- Fig 2: framework
ebm = build("cebm", dict(outer_bags=8, max_rounds=2000, learning_rate=0.01, min_samples_leaf=50), feats, 42).fit(X, y)
cmap = ebm.cmap; cimp_full = ebm.concept_scores(X).abs().mean(); icpt = ebm.intercept
S = pd.read_csv(f"{OUT}/artifacts/cebm_oof_terms.csv.gz"); tc = {t: [c for c, fs in cmap.items() if t.split(" & ")[0] in fs][0] for t in S.columns}
Cs = pd.DataFrame({c: S[[t for t in S.columns if tc[t] == c]].sum(1) for c in cmap}); cimp = Cs.abs().mean()
fig, ax = plt.subplots(figsize=(6.7, 2.95)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
def box(x, y0, w, h, txt, fc, tc="white", fs=7, ec="none", bold=False):
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.012", fc=fc, ec=ec, lw=0.7)); ax.text(x + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")
def arrow(x0, y0, x1, y1, c="#8a8a8a"): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7, shrinkA=0, shrinkB=0))
nf = sum(len(v) for v in cmap.values()); top, bot = 0.86, 0.04; gap = 0.5; hs = (top - bot) / (nf + gap * (len(cmap) - 1)); yy = top; sx, sw, sy, sh = 0.475, 0.2, 0.36, 0.25
for c, fs in cmap.items():
    y0 = yy
    for f in fs: box(0.0, yy - hs * 0.84, 0.15, hs * 0.84, f.replace("_", " "), "#f1f1f1", tc=INK, fs=6.4); yy -= hs
    yc = (y0 + yy + hs * 0.16) / 2; ch = max(hs * 1.75, (y0 - yy) * 0.82)
    box(0.215, yc - ch / 2, 0.19, ch, f"{CN[c]}\nmean |c$_k$| = {cimp[c]:.3f}", CC[c], fs=6.6)
    for i in range(len(fs)): arrow(0.152, y0 - hs * (i + 0.42), 0.213, yc)
    arrow(0.407, yc, sx - 0.003, sy + sh / 2); yy -= hs * gap
box(sx, sy, sw, sh, f"latent score\ns(x) = {icpt:.2f} + Σ$_k$ c$_k$(x)", "#3a3a3a", fs=6.8)
K = 6; lh = (top - bot) / K; t = [-np.inf] + list(thr) + [np.inf]
for j in range(K):
    lo_, hi_ = t[j], t[j + 1]; rng = f"s < {hi_:.2f}" if j == 0 else (f"s ≥ {lo_:.2f}" if j == K - 1 else f"{lo_:.2f} ≤ s < {hi_:.2f}")
    yb = top - lh * (j + 1) + lh * 0.1; box(0.745, yb, 0.255, lh * 0.8, f"{rng}  →  quality {3 + j}", "#eef3fb", tc=INK, fs=6.6); arrow(sx + sw + 0.003, sy + sh / 2, 0.742, yb + lh * 0.4)
for x, s_ in [(0.075, "11 raw features"), (0.31, "concept scores c$_k$(x)\n(shape functions + within-\nconcept pair terms)"), (0.575, "additive head"), (0.8725, "QWK-optimised cut-points")]:
    ax.text(x, 0.955, s_, ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
save(fig, "fig2_framework")

# ---------------- Fig 3: accuracy vs interpretability (paired differences vs the best black box)
# Shows: Fig 3, dot plot: models down, QWK difference vs LightGBM-Huber across, glass-box vs black-box; CA-EBM -0.0043 (SE 0.0025), best band rule -0.0032 (SE 0.0025).
rows = [("Linear: ridge + cut-points", "S2", "g"), ("Rule: quality = floor(alcohol) − 4 (no fitting)", "B0", "g"), ("Rule: best label per alcohol band (6 labels)", "B1", "g"),
        ("Lookup: smoothed mean per alcohol value", "ALC", "g"), ("CA-EBM, no pair terms (GAM)", "M2", "g"), ("CA-EBM (final model)", "M3", "g"),
        ("LightGBM, default capacity", "R1", "b"), ("XGBoost, regularised", "XGB", "b"), ("NNLS ensemble (3 seeds)", "E2", "b"), ("LightGBM-Huber, regularised (reference)", "R3", "b")]
fig, a = plt.subplots(figsize=(6.7, 2.6)); yy = np.arange(len(rows))[::-1]
for (lab, k, grp), yi in zip(rows, yy):
    d, se = R.loc[k, "d_vs_R3"], R.loc[k, "se_vs_R3"]; col = S1 if grp == "g" else S2
    if k != "R3": a.plot([d - 2 * se, d + 2 * se], [yi, yi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
    a.scatter([d], [yi], s=26, color=col, zorder=3, edgecolor=SURF, lw=0.8)
    a.text(0.0215 if d > -0.02 else d + 2 * se + 0.0012, yi, f"QWK {R.loc[k, 'qwk_mean']:.4f}", va="center", fontsize=6.5, color=INK2, ha="left")
a.axvline(0, color="#9e9e9e", lw=0.7, zorder=1); a.set_yticks(yy); a.set_yticklabels([r[0] for r in rows], fontsize=7); a.grid(axis="y", visible=False)
a.set_xlim(-0.037, 0.03); a.set_xlabel("difference in cross-validated QWK vs. LightGBM-Huber (paired over 10 folds; bar = ±2 corrected SE)")
a.scatter([], [], s=26, color=S1, label="glass-box (intrinsically interpretable)"); a.scatter([], [], s=26, color=S2, label="black-box (needs post-hoc explanation)")
a.legend(loc="lower left", fontsize=6.8, handletextpad=0.2, borderaxespad=0.2)
save(fig, "fig3_tradeoff")

# ---------------- Fig 4: global intrinsic explanation
# Shows: Fig 4, (a) mean |concept score| out-of-fold for 4 concepts, alcohol & body 0.283; (b-d) shape functions of alcohol, total SO2, sulphates on one shared y-scale.
S = pd.read_csv(f"{OUT}/artifacts/cebm_oof_terms.csv.gz"); tc = {t: [c for c, fs in cmap.items() if t.split(" & ")[0] in fs][0] for t in S.columns}
Cs = pd.DataFrame({c: S[[t for t in S.columns if tc[t] == c]].sum(1) for c in cmap}); cimp = Cs.abs().mean()
gl = ebm.m.explain_global(); names = list(gl.data()["names"])
fig, ax = plt.subplots(1, 4, figsize=(6.7, 2.05), gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1], wspace=0.45))
a = ax[0]; order = cimp.sort_values().index; a.barh([CN[c] for c in order], cimp[order].values, height=0.6, color=[CC[c] for c in order], zorder=2)
for i, c in enumerate(order): a.text(cimp[c] + 0.006, i, f"{cimp[c]:.3f}", va="center", fontsize=6.5, color=INK2)
a.set_xlim(0, 0.4); a.grid(axis="y", visible=False); a.set_xlabel("mean |concept score|"); a.set_title("(a) Concept importance"); a.tick_params(axis="y", labelsize=6.8)
for a, (t, lab) in zip(ax[1:], [("alcohol", "(b) alcohol"), ("total_sulfur_dioxide", "(c) total SO$_2$"), ("free_sulfur_dioxide", "(d) free SO$_2$")]):
    d = gl.data(names.index(t)); xs = np.asarray(d["names"], float); s_ = np.asarray(d["scores"], float); lb = np.asarray(d.get("lower_bounds", s_), float); ub = np.asarray(d.get("upper_bounds", s_), float)
    lo_, hi_ = np.percentile(X[t], [0.5, 99.5]); col = CC[tc[t]]
    a.fill_between(xs, np.append(lb, lb[-1]), np.append(ub, ub[-1]), step="post", color=col, alpha=0.2, lw=0)
    a.step(xs, np.append(s_, s_[-1]), where="post", color=col, lw=1.4); a.axhline(0, color="#9e9e9e", lw=0.6); a.set_xlim(lo_, hi_); a.set_ylim(-0.55, 1.05)
    a.set_title(lab); a.set_xlabel({"alcohol": "% vol", "total_sulfur_dioxide": "mg/L", "free_sulfur_dioxide": "mg/L"}[t])
ax[1].set_ylabel("contribution to s(x)")
for a in ax[2:]: a.set_yticklabels([])
save(fig, "fig4_global")

# ---------------- Fig 5: case studies (out-of-fold explanations)
# Shows: Fig 5, (a,b) concept contributions for case A (true 8, score 6.68 -> 8) and case C (true 3, score 6.28 -> 7); (c) out-of-fold score densities for true <=4, 5-6, >=7 with the five cut-points.
cs = pd.read_csv(f"{OUT}/tables/case_studies.csv").set_index("case"); oof = np.load(f"{OUT}/artifacts/cebm_scores.npz")["oof"]
fig, ax = plt.subplots(1, 3, figsize=(6.7, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=0.55))
for a, key, lab in [(ax[0], "A_correct_high_quality", "(a) Case A: true 8, predicted 8"), (ax[1], "C_largest_error", "(b) Case C: true 3, predicted 7")]:
    r = cs.loc[key]; v = Cs.iloc[int(r.row)]; icp = oof[int(r.row)] - S.iloc[int(r.row)].sum(); order = list(cmap)[::-1]      # exact (unrounded) out-of-fold values
    a.barh([CN[c] for c in order], [v[c] for c in order], height=0.6, color=[CC[c] for c in order], zorder=2); a.axvline(0, color="#9e9e9e", lw=0.6)
    a.set_xlim(-0.2, 1.0); a.grid(axis="y", visible=False); a.set_title(lab); a.tick_params(axis="y", labelsize=6.8); a.set_xlabel("concept score c$_k$(x)")
    a.text(0.98, 0.5, f"s = {icp:.2f} + {v.sum():.2f} = {oof[int(r.row)]:.2f}\nalcohol = {r.alcohol:g}% vol", transform=a.transAxes, ha="right", va="center", fontsize=6.5, color=INK2)
ax[1].set_yticklabels([])
a = ax[2]; gs = [("true 3–4", y <= 4, S2), ("true 5–6", (y >= 5) & (y <= 6), "#9e9e9e"), ("true 7–8", y >= 7, S1)]; bins = np.linspace(4.6, 7.1, 60)
for lab, m, col in gs: a.hist(oof[m], bins=bins, density=True, histtype="step", lw=1.3, color=col, label=lab)
for tt in thr[1:]: a.axvline(tt, color=INK2, lw=0.6, ls=(0, (2, 2)))
for key, mk in [("A_correct_high_quality", "A"), ("C_largest_error", "C")]: a.annotate(mk, xy=(cs.loc[key, "cebm_score"], 0), xytext=(cs.loc[key, "cebm_score"], -0.55), ha="center", fontsize=7, fontweight="bold", arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK))
a.set_xlim(4.6, 7.1); a.set_ylim(-0.75, None); a.set_xlabel("out-of-fold score s(x)  (dashed: cut-points)"); a.set_ylabel("density"); a.set_title("(c) Score overlap between classes"); a.legend(fontsize=6.3, loc="upper right", handlelength=1.2)
save(fig, "fig5_cases")
print("concept importance (out-of-fold):", cimp.round(4).to_dict(), "| full-data intercept %.3f" % icpt, "| full-data mean|c_k|:", cimp_full.round(3).to_dict())
d = gl.data(names.index("alcohol")); xs = np.asarray(d["names"], float); s_ = np.asarray(d["scores"], float)
for v in (9.5, 9.95, 10.05, 10.5, 10.95, 11.05, 11.5, 11.95, 12.05, 12.5): print(f"  alcohol shape at {v}: {s_[min(np.searchsorted(xs, v, side='right') - 1, len(s_) - 1)]:+.3f}")
for t in ("total_sulfur_dioxide", "free_sulfur_dioxide"):
    d = gl.data(names.index(t)); s_ = np.asarray(d["scores"], float); xs = np.asarray(d["names"], float); lo_, hi_ = np.percentile(X[t], [0.5, 99.5]); m = (xs[:-1] >= lo_) & (xs[:-1] <= hi_); print(f"  {t} shape range in the central 99%: {s_[m].min():+.3f} .. {s_[m].max():+.3f}")
print("share of true 3-4 rows whose out-of-fold score is above the 6->7 cut-point: %.3f ; of true 7-8 rows: %.3f" % ((oof[y <= 4] >= thr[3]).mean(), (oof[y >= 7] >= thr[3]).mean()))
