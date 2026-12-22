# Assignment 3 - code behind the report numbers

Uses only the competition files (train.csv, test.csv, sample_submission.csv); put them in `data/`.
Needs: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, interpret, shap, matplotlib (and node + the `docx` package for the report).

1. `python pipeline_v4/run_v4.py --train data/train.csv --test data/test.csv --sample data/sample_submission.csv --out outputs_v4 --n-seeds 3`
   The submitted v4 pipeline (same code as the Kaggle notebook). Writes the ablation table, CA-EBM scores and submissions.
2. `python analysis/extra_rows.py pipeline_v4 data outputs_v4` - per-fold QWK for every model in Fig. 3 / Table 2,
   adds the rule rows B0, B1 and the corrected F2; checks that recomputed means equal `ablation_v4.csv`.
3. `python analysis/eda.py data` - data profile used in Section 1.
4. `python analysis/a_ceiling.py data analysis out` - integer-band structure, band-rule CV, residual R^2, rare-class AUC (run before 5).
5. `python analysis/d_more.py data analysis out` - other model families, stacking, self-training, within-band R^2.
6. `python analysis/c_f2.py data analysis` - why the original F2 row scored 0.4103.
7. `python analysis/figures.py pipeline_v4 data outputs_v4 figs` - the five report figures.

`tables/` holds the CSVs these runs produced; `logs/` holds their printed output.
All CV numbers use 10 stratified folds with random_state 42; cut-points are refitted on the training folds only.
