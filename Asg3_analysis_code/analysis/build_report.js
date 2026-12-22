// Builds Asg3_314552039.docx. Every number below is taken from outputs_v4/tables/*.csv, outputs_v4/tables/report_rows.csv,
// outputs_v4/artifacts/final_v4.json or the analysis logs (eda.py, a_ceiling.py, d_more.py, figures.py).
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle,
        ShadingType, LevelFormat, HeadingLevel, Footer, PageNumber, TableLayoutType, VerticalAlign } = require("docx");
const FIG = __dirname + "/figs/";
const FONT = "Times New Roman", BODY = 22, SMALL = 18, TEXTW = 9638;            // 11 pt body, 9 pt tables/captions, 17 cm text width
const sizeOf = f => { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };

// tiny inline markup: [b]..[/b] [i]..[/i] [sub]..[/sub] [sup]..[/sup]
function runs(s, base = {}) {
  const out = []; const st = { bold: false, italics: false, subScript: false, superScript: false };
  for (const tok of s.split(/(\[\/?(?:b|i|sub|sup)\])/)) {
    const m = tok.match(/^\[(\/?)(b|i|sub|sup)\]$/);
    if (m) { const k = { b: "bold", i: "italics", sub: "subScript", sup: "superScript" }[m[2]]; st[k] = !m[1]; continue; }
    if (tok) out.push(new TextRun({ text: tok, font: FONT, size: BODY, ...base, ...st, bold: st.bold || !!base.bold, italics: st.italics || !!base.italics }));
  }
  return out;
}
const P = (s, o = {}) => new Paragraph({ children: runs(s, o.run || {}), alignment: o.align || AlignmentType.JUSTIFIED, spacing: { after: o.after ?? 80, before: o.before ?? 0, line: 252 }, keepNext: o.keepNext, indent: o.indent });
const B = s => new Paragraph({ children: runs(s), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 50, line: 252 } });
const H1 = s => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: s, font: FONT, size: 26, bold: true })], spacing: { before: 160, after: 60 }, keepNext: true });
const Q = s => new Paragraph({ children: [new TextRun({ text: s, font: FONT, size: 20, italics: true, color: "444444" })], spacing: { after: 80 }, keepNext: true,
                                border: { left: { style: BorderStyle.SINGLE, size: 12, color: "257DE0", space: 6 } }, indent: { left: 120 } });
function FIGURE(file, caption) {
  const [w, h] = sizeOf(FIG + file); const W = 642;                            // 6.69 in at 96 px/in
  return [new Paragraph({ children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file), transformation: { width: W, height: Math.round(W * h / w) },
            altText: { title: caption.split(".")[0], description: caption, name: file } })], alignment: AlignmentType.CENTER, spacing: { before: 60, after: 20 }, keepNext: true }),
          new Paragraph({ children: runs(caption, { size: SMALL }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 228 } })];
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" }, none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function cell(text, w, o = {}) {
  return new TableCell({ width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER, columnSpan: o.span,
    shading: o.fill ? { type: ShadingType.CLEAR, color: "auto", fill: o.fill } : undefined,
    margins: { top: 15, bottom: 15, left: 70, right: 70 },
    borders: { top: o.top ? thin : none, bottom: o.bottom ? thin : none, left: none, right: none },
    children: [new Paragraph({ children: runs(text, { size: SMALL, bold: !!o.bold }), alignment: o.align || AlignmentType.LEFT, spacing: { after: 0, line: 228 } })] });
}
function TABLE(widths, header, rows, caption) {
  const R = AlignmentType.RIGHT, C = AlignmentType.CENTER;
  const al = i => (i >= 2 ? R : AlignmentType.LEFT);
  const trs = [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, widths[i], { bold: true, top: true, bottom: true, align: al(i) })) })];
  rows.forEach((r, k) => {
    const last = k === rows.length - 1;
    if (typeof r === "string") trs.push(new TableRow({ children: [cell(`[i]${r}[/i]`, TEXTW, { span: widths.length, fill: "F2F5FA", bottom: last })] }));
    else trs.push(new TableRow({ children: r.map((t, i) => cell(t, widths[i], { align: al(i), bottom: last, bold: r.bold })) }));
  });
  return [new Paragraph({ children: runs(caption, { size: SMALL }), spacing: { before: 60, after: 40, line: 228 }, keepNext: true }),
          new Table({ width: { size: TEXTW, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED, rows: trs })];
}
const s = (x) => `s(x) = β[sub]0[/sub] + Σ[sub]k[/sub] c[sub]k[/sub](x)`;

// ------------------------------------------------------------------ content
const head = [
  new Paragraph({ children: [new TextRun({ text: "Assignment 3: Explainable Model for Wine Quality Inference", font: FONT, size: 30, bold: true })], alignment: AlignmentType.CENTER, spacing: { after: 40 } }),
  new Paragraph({ children: runs("Student ID / Kaggle display name: 314552039   |   Big Data Analytics Techniques and Applications, Fall 2026", { size: 20 }), alignment: AlignmentType.CENTER, spacing: { after: 40 } }),
  new Paragraph({ children: runs("[b]Final model:[/b] Concept-Additive EBM (CA-EBM), intrinsically interpretable   |   [b]Public leaderboard QWK: 0.4401[/b] (Baseline 3: 0.4364)", { size: 20 }),
                  alignment: AlignmentType.CENTER, spacing: { after: 100 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "BFBFBF", space: 4 } } }),
];

const sec1 = [
  H1("1. Preliminary Analysis"),
  Q("(10%) Please provide preliminary analyses to support your model design (e.g., feature analysis, baseline performance)."),
  P("[b]Data.[/b] The training set has 15,000 wines and the test set 10,000, each with 11 physicochemical features; there are no missing values and no duplicated feature rows. Labels range from 3 to 8 and are strongly imbalanced: qualities 5 and 6 make up 82.4% of the training set, and 3, 4 and 8 together only 5.0% (Fig. 1a). An adversarial classifier cannot separate train from test rows (AUC 0.497), so stratified 10-fold cross-validation (CV) on the training set is a fair proxy for the leaderboard; all CV numbers below use the same 10 folds."),
  P("[b]One feature carries almost all of the signal.[/b] Alcohol has a Spearman correlation of 0.39 with quality; every other feature has |ρ| ≤ 0.09 (Fig. 1c). Alcohol takes only 60 distinct values, and mean quality behaves like a staircase in its integer part (Fig. 1b): 5.38 for 9.x% (n = 8,105), 5.75 for 10.x% (n = 3,647), 6.17 for 11.x% (n = 2,499) and 6.48 for 12.x% (n = 703). Inside a band the slope of quality on the decimal part is indistinguishable from zero (−0.006 ± 0.033, −0.007 ± 0.044 and +0.009 ± 0.061 for bands 9–11, slope ± SE), while crossing an integer adds +0.41, +0.42 and +0.34. Out-of-fold, the band mean alone explains R[sup]2[/sup] = 0.180 of the label variance; a LightGBM model of the remaining residual using the other ten features adds only 0.002, and within bands 9–11 those ten features have out-of-fold R[sup]2[/sup] ≤ 0. Engineered ratios add no new information either (alcohol/density has ρ = 0.998 with alcohol)."),
  ...FIGURE("fig1_eda.png", "[b]Figure 1.[/b] (a) Training label distribution. (b) Mean quality for each alcohol value with at least 20 wines (dot area ∝ count) and the mean of each integer band 9–12 (orange). (c) Spearman correlation of each feature with quality."),
  ...TABLE([5300, 2438, 1900], ["Baseline (10-fold CV)", "Features", "QWK (mean ± SD)"], [
    ["Majority class", "–", "0.0000"],
    ["Ridge regression, rounded to the nearest integer", "all 11", "0.2814 ± 0.0203"],
    ["Ridge regression + QWK-optimised cut-points", "all 11", "0.4063 ± 0.0196"],
    ["LightGBM multiclass, most probable class (argmax)", "all 11", "0.3754 ± 0.0174"],
    ["LightGBM-Huber (regularised) + cut-points", "10, without alcohol", "0.1467 ± 0.0121"],
    ["Rule: quality = floor(alcohol) − 4, no fitting", "alcohol", "0.4186 ± 0.0192"],
    ["LightGBM-Huber (regularised) + cut-points", "all 11", "0.4231 ± 0.0194"],
  ], "[b]Table 1.[/b] Baselines. SD is the standard deviation of the 10 fold scores."),
  P("[b]Implications for the design.[/b]", { before: 80, keepNext: true }),
  B("[b]Treat the label as ordinal.[/b] A continuous score followed by cut-points tuned for QWK beats rounding by 0.125 (ridge) and beats nominal argmax classification (Table 2, O1 vs O2)."),
  B("[b]Keep capacity low and the structure additive.[/b] The signal is one monotone staircase plus very weak effects, so a large model mostly fits noise (default-capacity LightGBM: 0.3951, Table 2 R1)."),
  B("[b]Make the staircase visible.[/b] A glass-box additive model can show the alcohol step function and, just as importantly, show that the other features contribute little; a zero-parameter rule already reaches 0.4186, so a black box has very little room to add accuracy."),
];

const sec2 = [
  H1("2. Model Design"),
  Q("(10%) Please provide the figure of your model framework and explain how your design balances explainability and model performance."),
  ...FIGURE("fig2_framework.png", "[b]Figure 2.[/b] Framework of the CA-EBM. Each feature has a shape function; pairwise terms are allowed only between features of the same concept, so every term belongs to exactly one concept and the score is the intercept plus four named concept scores. Mean |c[sub]k[/sub]| is the out-of-fold average magnitude; the cut-points are fitted on all out-of-fold scores and applied to the test set."),
  P("[b]Concepts.[/b] The 11 features are grouped a priori, by oenological meaning, into four concepts: alcohol & body (alcohol, density), acidity (fixed and volatile acidity, citric acid, pH), preservatives (free and total SO[sub]2[/sub], sulphates) and sweetness & salt (residual sugar, chlorides). The data have no concept annotations, so this is not a supervised concept bottleneck model [3]; in the taxonomy of Lecture 6 it is an explainable-by-design model without annotated concepts, close to a self-explaining network whose relevance weights are fixed to 1 [4]."),
  P(`[b]Score and decision layer.[/b] The latent score is ${s()}, with c[sub]k[/sub](x) = Σ[sub]j∈k[/sub] f[sub]j[/sub](x[sub]j[/sub]) + Σ[sub]j<l; j,l∈k[/sub] f[sub]jl[/sub](x[sub]j[/sub], x[sub]l[/sub]). The f's are boosted shape functions of an Explainable Boosting Machine [5, 6] (22 terms: 11 single-feature and 11 within-concept pairs; 8 outer bags, 2,000 rounds, learning rate 0.01, at least 50 samples per leaf). The score is exactly the sum of its terms (largest numerical residual 4×10[sup]−15[/sup]). Five cut-points convert s(x) into a label; they maximise QWK on out-of-fold scores (Nelder–Mead from the .5 points, then coordinate descent) and are refitted on the nine training folds inside CV. As a post-hoc comparison we keep a black-box NNLS-weighted ensemble of LightGBM-Huber, XGBoost and an alcohol target-mean lookup, explained with TreeSHAP [7].`),
  ...FIGURE("fig3_tradeoff.png", "[b]Figure 3.[/b] Accuracy versus interpretability. Each row is the paired fold-wise QWK difference to the best single black box (regularised LightGBM-Huber); bars are ±2 standard errors corrected for overlapping training sets [8]. Apart from the linear model, every glass-box model (blue) lies within 0.005 of the best black box."),
  P("[b]How the design balances explainability and performance.[/b]", { keepNext: true }),
  B("[b]The accuracy cost is small and not significant.[/b] CA-EBM scores 0.4188 in CV, 0.0043 below LightGBM-Huber (SE 0.0025, i.e. within 2 SE) and 0.0031 below the 3-seed ensemble (SE 0.0020). On the public leaderboard CA-EBM obtained 0.4401, against 0.4403 for our earlier black-box ensemble submission. As Rudin [2] argues, the expected trade-off does not appear here (Fig. 3)."),
  B("[b]Readable by construction.[/b] Additive shape functions capture the alcohol staircase, and no term crosses concepts, so each wine is explained by four numbers."),
  B("[b]A decision rule fixed in advance:[/b] submit the glass box unless the 3-seed black-box ensemble is better by more than 2 corrected SE on the same folds. It was not (1.5 SE)."),
  B("[b]Why not just the rule?[/b] The zero-parameter rule floor(alcohol) − 4 is as accurate as CA-EBM (difference −0.0002, SE 0.0012), but it cannot show how much the other ten features matter or explain individual wines; CA-EBM keeps the rule's transparency and adds these explanations."),
];

const fm = "0.0000";
const sec3 = [
  H1("3. Ablation Study"),
  Q("(10%) Report your final public leaderboard score on Kaggle and conduct an ablation study to evaluate the effectiveness of your model design."),
  P("[b]Final public leaderboard score: 0.4401[/b] (CA-EBM), above Baseline 3 (0.4364). [b]Protocol:[/b] every row uses the same 10 stratified folds and one seed, and refits the cut-points on the training folds. Δ is the paired fold-wise difference to the row named in “vs”, with a standard error corrected for overlapping training sets [8]; * marks a difference larger than 2 SE in absolute value.", { keepNext: true }),
  ...TABLE([600, 5838, 1000, 600, 1600], ["Step", "Variant", "CV QWK", "vs", "Δ (SE)"], [
    "Output layer: ordinal score + cut-points",
    ["S1", "Ridge, plain rounding", "0.2814", "", ""],
    ["S2", "Ridge + QWK cut-points", "0.4063", "S1", "+0.1249 (0.0098)*"],
    ["O1", "LightGBM multiclass, argmax (ignores label order)", "0.3754", "", ""],
    ["O2", "LightGBM multiclass, expected value + cut-points", "0.4208", "O1", "+0.0454 (0.0061)*"],
    ["O3", "LightGBM cumulative ordinal (Frank–Hall [9]) + cut-points", "0.4197", "O2", "−0.0011 (0.0019)"],
    ["T1", "CA-EBM with plain rounding instead of cut-points", "0.3210", "M3", "−0.0978 (0.0071)*"],
    ["T2", "CA-EBM with bootstrap-bagged cut-points", "0.4181", "M3", "−0.0007 (0.0010)"],
    "Capacity",
    ["R1", "LightGBM regression, default capacity (31 leaves, 700 trees)", "0.3951", "", ""],
    ["R2", "+ heavy regularisation (7 leaves, depth 3, min. 200 per leaf, λ = 10)", "0.4220", "R1", "+0.0269 (0.0037)*"],
    ["R3", "+ Huber loss (best single black box)", "0.4231", "R2", "+0.0010 (0.0011)"],
    "Features",
    ["F1", "R3 with alcohol only", "0.4196", "R3", "−0.0035 (0.0030)"],
    ["F3", "R3 + 3 ratio features (SO₂ ratio, acidity ratio, alcohol/sugar)", "0.4203", "R3", "−0.0028 (0.0010)*"],
    ["F4", "R3 + 4 ratio features (adds alcohol/density)", "0.4207", "R3", "−0.0024 (0.0016)"],
    ["B0", "Rule: quality = floor(alcohol) − 4, no fitting", "0.4186", "R3", "−0.0045 (0.0015)*"],
    ["B1", "Rule: best label for each integer alcohol band", "0.4199", "R3", "−0.0032 (0.0025)"],
    ["F2", "Rule: 4-leaf tree on alcohol, labels by exhaustive search†", "0.4185", "R3", "−0.0045 (0.0015)*"],
    "Model structure",
    ["M1", "LightGBM-Huber stumps (depth 1, purely additive)", "0.4184", "R3", "−0.0046 (0.0024)"],
    ["M2", "CA-EBM without pair terms (GAM)", "0.4194", "R3", "−0.0036 (0.0020)"],
    Object.assign(["M3", "CA-EBM with within-concept pairs (final model)", "0.4188", "M2", "−0.0007 (0.0010)"], { bold: true }),
    "Concept knock-out: one concept score removed from M3",
    ["C1", "without alcohol & body", "0.0648", "M3", "−0.3540 (0.0125)*"],
    ["C2", "without acidity", "0.4181", "M3", "−0.0007 (0.0010)"],
    ["C3", "without preservatives", "0.4166", "M3", "−0.0022 (0.0013)"],
    ["C4", "without sweetness & salt", "0.4188", "M3", "+0.0001 (0.0016)"],
    "Black-box comparison (post-hoc explanations only)",
    ["E1", "NNLS ensemble (LightGBM-Huber + XGBoost + alcohol lookup), 1 seed", "0.4219", "M3", "+0.0031 (0.0015)*"],
    ["E2", "NNLS ensemble, 3 seeds averaged", "0.4218", "M3", "+0.0031 (0.0020)"],
  ], "[b]Table 2.[/b] Ablation study (10-fold CV QWK). † The original version of this row searched continuous cut-points on a score with only four values; in one fold a cut-point fell between near-identical leaf values (5.75 vs 5.7509) and the whole 10.x band was labelled 7, giving 0.4103 ± 0.0306. Assigning one label per band by exhaustive search fixes this."),
  P("[b]Findings.[/b]", { before: 100, keepNext: true }),
  B("[b]The ordinal output layer is the most effective component:[/b] cut-points add 0.125 to ridge and 0.098 to CA-EBM (T1), and ignoring the label order costs 0.045 (O1). How the cut-points are fitted matters little (T2, O3)."),
  B("[b]Low capacity is essential:[/b] regularisation adds 0.027 (R1→R2); more capacity only fits noise."),
  B("[b]Alcohol is enough; extra features are not:[/b] alcohol alone is within 0.0035 of all 11 features (F1, not significant); ratio features slightly hurt (F3, F4); and the rules B0, B1 and F2, which give one label per alcohol band, reach 0.4185–0.4199."),
  B("[b]Interactions add nothing:[/b] purely additive models (M1, M2) are within 0.005 of R3, and the within-concept pairs change CA-EBM by −0.0007 (M3 vs M2). We keep the pairs because they cost nothing and complete the concept decomposition."),
  B("[b]Concept knock-out confirms the explanation:[/b] removing alcohol & body destroys the model (−0.354), while removing any other concept changes QWK by at most 0.0022."),
  B("[b]The black box buys about 0.003:[/b] the ensemble is 0.0031 ahead in CV (1.5 SE with 3 seeds; just over 2 SE with one seed, E1) and equal on the public leaderboard (0.4403 vs 0.4401), so the glass box was kept."),
];

const sec4 = [
  H1("4. Model Explainability"),
  Q("(10%) How does your model explain its outcomes (intrinsic or post-hoc)? Please provide at least one case study with supporting visualizations."),
  P(`[b]Intrinsic.[/b] CA-EBM explains itself: every prediction is the sum ${s()} that the model actually computes, so the explanation is exact and needs no surrogate. It explains at three levels; all case explanations below use the fold model that never saw the wine.`),
  B("[b]Global, concept level (Fig. 4a).[/b] Mean |c[sub]k[/sub]| out-of-fold is 0.283 for alcohol & body, 0.037 for preservatives, 0.028 for acidity and 0.017 for sweetness & salt: one concept drives the model, matching the knock-out ablation (C1–C4)."),
  B("[b]Global, feature level (Fig. 4b–d).[/b] The alcohol shape function reproduces the staircase of Fig. 1b: −0.26 at 9.5%, +0.07 at 10.5%, +0.44 at 11.05% and +0.76 at 12.05%. Over the central 99% of their ranges, total SO[sub]2[/sub] moves the score only between −0.15 and +0.05, and free SO[sub]2[/sub] between −0.06 and +0.04."),
  ...FIGURE("fig4_global.png", "[b]Figure 4.[/b] Global intrinsic explanation. (a) Mean absolute out-of-fold concept score. (b–d) Shape functions (full-data fit, shaded band = bagging error) of the three most important features, drawn on the same vertical scale."),
  B("[b]Case A, correct high quality (train id 14566, true 8, alcohol 12.6%; Fig. 5a).[/b] s = 5.65 + 0.90 (alcohol & body) + 0.09 (acidity) + 0.02 (preservatives) + 0.01 (sweetness & salt) = 6.67, above the last cut-point 6.36, so the model predicts 8. The alcohol shape function alone contributes +0.90; fixed acidity (11.4 g/L) adds +0.10."),
  B("[b]Case C, a 4-grade error, the largest out-of-fold (train id 4097, true 3, alcohol 11.2%; Fig. 5b).[/b] s = 5.65 + 0.51 + 0.12 + 0.04 − 0.04 = 6.28, between the cut-points 6.03 and 6.36, so the model predicts 7. The explanation shows why: alcohol pushes the score up (+0.49) and no concept pulls it down (the largest negative term is residual sugar, −0.04). None of the model's terms marks this wine as poor, and such wines are common: 17.9% of wines rated 3–4 score above the 6/7 cut-point (Fig. 5c). This overlap, which no feature resolves, is why no model in Table 2 exceeds 0.424."),
  ...FIGURE("fig5_cases.png", "[b]Figure 5.[/b] Case studies with out-of-fold explanations. (a, b) Concept scores of cases A and C; the score is the intercept plus their sum. (c) Distribution of out-of-fold scores for wines rated 3–4, 5–6 and 7–8, with the cut-points (dashed) and the two cases marked."),
  P("[b]Post-hoc cross-check.[/b] TreeSHAP on the black-box ensemble tells the same story: the rank correlation between its global feature importance and that of CA-EBM is 0.94, with alcohol first in both, and the alcohol attribution is +0.82 (SHAP) vs +0.90 (CA-EBM) for case A and +0.50 vs +0.49 for case C. The glass box therefore gives the same explanation as the post-hoc method, but exactly and without a second model."),
  P("[b]Limitations.[/b] The concepts are defined by grouping features, not learned or annotated. Rare grades are barely predictable from these features (out-of-fold AUC 0.526 for quality ≤ 4), and the data are a synthetic version of the original wine data [1]. CV numbers come from a re-run of the submitted code with the same folds and seeds; the Kaggle run that produced the submitted file reported CA-EBM CV 0.4191 (library-version differences), and its test labels agree with this re-run for 9,996 of 10,000 wines."),
];

const refs = [
  "[1] P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems 47(4):547–553, 2009.",
  "[2] C. Rudin. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence 1(5):206–215, 2019.",
  "[3] P. W. Koh et al. Concept bottleneck models. ICML, 2020.",
  "[4] D. Alvarez-Melis, T. Jaakkola. Towards robust interpretability with self-explaining neural networks. NeurIPS 31, 2018.",
  "[5] Y. Lou, R. Caruana, J. Gehrke, G. Hooker. Accurate intelligible models with pairwise interactions. KDD, 623–631, 2013.",
  "[6] H. Nori, S. Jenkins, P. Koch, R. Caruana. InterpretML: A unified framework for machine learning interpretability. arXiv:1909.09223, 2019.",
  "[7] S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. NeurIPS 30, 2017.",
  "[8] C. Nadeau, Y. Bengio. Inference for the generalization error. Machine Learning 52:239–281, 2003.",
  "[9] E. Frank, M. Hall. A simple approach to ordinal classification. ECML, LNAI 2167, 145–156, 2001.",
].map(r => new Paragraph({ children: runs(r, { size: SMALL }), spacing: { after: 20, line: 228 }, indent: { left: 340, hanging: 340 } }));

const doc = new Document({
  creator: "314552039", title: "Assignment 3: Explainable Model for Wine Quality Inference",
  styles: { default: { document: { run: { font: FONT, size: BODY } } },
            paragraphStyles: [{ id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
                                run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 160, after: 60 }, keepNext: true, outlineLevel: 0 } }] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "666666" })] })] }) },
    children: [...head, ...sec1, ...sec2, ...sec3, ...sec4, H1("References"), ...refs],
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[2], b); console.log("wrote", process.argv[2]); });
