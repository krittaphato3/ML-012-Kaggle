# AGENTS.md — Task 1 (Anti-Cheat Pre-Filter) tracker

Living document for the Task 1 workstream of the **CPE342 Player Intelligence System** Kaggle competition
(`player-intelligence-system-cpe-342-ml`). Anyone (human or agent) picking this up should be able to see **what was
tried, what it scored, what was adopted, and which commit produced which submission** without re-running anything.

---

## 1. Project layout

```
Kaggle/
├── task1_anticheat.ipynb          # THE deliverable notebook (run top-to-bottom, ~15 min on CPU)
├── AGENTS.md                      # this file
├── .gitignore                     # excludes raw data, .venv, scratch
├── Deliverable/
│   ├── submission.csv             # competition schema; ONLY task1 populated
│   ├── submission_task1.csv       # id, task1  (task1-only slice)
│   ├── oof_task1.csv              # OOF scores/labels for the report
│   ├── test_predictions_task1.csv # test scores + hard labels
│   └── figures/                   # EDA + diagnostics plots exported by the notebook
└── cpe342-kaggle-main/            # raw Kaggle data — NOT committed
```

Team repository: `https://github.com/krittaphato3/ML-012-Kaggle`
Branches: `main` (final only), `staging` (integration), `task1` … `task5` (per-owner work).
**Workflow: `task1` → `staging` → (later, once validated) `main`.**

## 2. Environment

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/Scripts/python.exe numpy pandas scikit-learn lightgbm xgboost catboost \
    scipy matplotlib seaborn jupyterlab nbformat nbclient nbconvert ipykernel
.venv/Scripts/python.exe -m ipykernel install --sys-prefix --name task1 --display-name "Python (task1)"
.venv/Scripts/python.exe -m jupyter lab    # or: jupyter nbconvert --execute --inplace task1_anticheat.ipynb
```

Machine: Ryzen 9 8940HX + RTX 5070 Ti Laptop 12 GB. Task 1 is tabular → everything runs on CPU trees + scikit-learn;
the GPU is irrelevant for this task (it is needed for task 4).

Rules compliance for Task 1: no pretrained models, no external data, no AutoML; no test-set usage of any kind
(no pseudo-labels from test — the 13,184 label-masked rows used here belong to **train**).

## 3. Data facts (established by EDA, not assumed)

| Fact | Evidence | Consequence |
|---|---|---|
| 104,000 train rows, 25,889 test rows, 31 numeric features | load cell | — |
| 90,816 labelled + **13,184 label-masked** train rows | `is_cheater` NaN 12.68 % | legal semi-supervised pool |
| Class balance 59,091 / 31,725 → positive rate 0.349 | value_counts | imbalance is mild; no aggressive resampling needed |
| Missingness is **MCAR** and label-independent | per-column χ² vs target ≈ 1, identical class means of missing-count | impute / let GBM handle NaN; null-indicators useless |
| Missing *rates* differ train vs test per column (mask applied separately) | 0.6 % vs 14.4 % on `account_age_days` | harmless, but do not model missingness |
| Feature **values** are identically distributed train vs test | per-feature KS ≤ 0.011, max mean shift 0.02 σ | no covariate-shift correction needed |
| Adversarial validation train-vs-test AUC ≈ 0.90 | driven **entirely by which columns are masked** (different masking per split) | nuisance shift, label-independent → ignore; do *not* "fix" with imputation |
| Median imputation is worse than native NaN | CV AUC 0.8903 vs 0.8917 | keep native NaN handling (LightGBM/XGBoost/CatBoost all support it) |
| Features are **near-independent** (mean \|ρ\| = 0.018) | correlation matrix | no PCA / dropping collinear columns |
| Most features are univariately useless (\|AUC−0.5\|<0.01 for ~half) | univariate AUC scan | the label is an **interaction** rule |
| Best single feature ≈ AUC 0.67 (`reports_received`) vs 0.89 for the full model | §2.3 / §4 | interaction-capable models required |
| Additive GAM 0.851 < GBM 0.891 AUC | §2.5 GAM test | interactions are real and worth modelling |

## 4. Approach actually used

1. Fixed 5-fold `StratifiedKFold(seed=42)` used by **every** model/ablation/stack weight → comparable, stackable OOF.
2. Feature engineering (26 domain ratios/products) built and **rejected** by CV ablation (no OOF gain) — decision is
   data-driven in the notebook (§3), the pipeline keeps whichever wins.
3. Model zoo: tuned LightGBM, XGBoost, CatBoost, RandomForest, ExtraTrees.
4. Greedy hill-climb stack on **rank-transformed** OOF predictions.
5. Pseudo-labelling of the 13,184 masked train rows, kept only if OOF AUC improves.
6. **Macro-F₂ threshold optimisation** (0.5 is not optimal), plus per-fold threshold-stability analysis.
7. Refit on all data with median CV iterations × 1.1, 3 seeds averaged, then blend test predictions with the same
   weights and threshold.

## 5. Experiment log (measured, same folds where comparable)

| # | Experiment | OOF AUC | OOF macro-F₂ | Verdict |
|---|---|---|---|---|
| 1 | LightGBM baseline, raw 31 features | 0.89166 | 0.77983 @0.405 | reference point |
| 2 | + 26 engineered features | 0.89118 | 0.77945 | **rejected** (no gain) |
| 3 | Logistic regression / LDA / QDA / GaussianNB | 0.765 / 0.763 / 0.761 / 0.736 | 0.683 / 0.682 / 0.681 / 0.666 | far below trees |
| 4 | Spline GAM (additive, 12 knots) | 0.85125 | 0.74167 | confirms interactions |
| 5 | MLP 256-128-64 (sklearn) | 0.78426 | 0.69146 | weak, not worth GPU tuning |
| 6 | LightGBM param sweep (7 configs: leaves 15→255, mcs 20→150, colsample .5→.9, λ 0→10) | 0.8903–0.8918 | 0.7783–0.7805 | all within ±0.0015 → **saturated**; best = leaves 31, mcs 60, colsample .8, λ 5 |
| 7 | LightGBM, 3-seed bag | 0.89196 | 0.78037 | small stabilisation gain |
| 8 | XGBoost (depth 8) | 0.89068 | 0.77990 | keep for diversity |
| 9 | CatBoost (depth 7) | 0.88645 | 0.77493 | keep for diversity |
| 10 | RandomForest 500 | 0.88531 | 0.77488 | keep for diversity |
| 11 | ExtraTrees 500 | 0.85860 | 0.75250 | mostly dropped by the stack |
| 12 | Pseudo-labels on 13,184 masked rows (conf ≥ 0.8, weight 0.3) | 0.89204 | 0.78037 | small but positive |
| 13 | Greedy hill-climb stack (lgbm×2, xgb, cat) | 0.89248 | 0.78106 | adopted |
| 13b | Stack + pseudo-labelled LGBM member (weights lgbm 1 / xgb 1 / cat 1 / lgbm_pseudo 2) | **0.89278** | **0.78122** | **final** |
| 14 | Deep (255 leaves) vs shallow (8 leaves) GBM | 0.89066 / 0.89068 | — | capacity is not the bottleneck → **label-noise ceiling** |

**Reading of the results.** Nine very different model families converge on AUC ≈ 0.886–0.892 and macro-F₂ ≈ 0.78.
Deep and shallow trees tie. A 26-feature interaction set adds nothing. That is the signature of an **irreducible label
noise floor**, not of under-fitting: the remaining errors are cases where the recorded label contradicts the behavioural
features. Further tuning is expected to buy ≤ 0.001 AUC, so effort is spent on ensembling + threshold calibration instead.

## 6. Results (final — from the executed notebook, §10)

Authoritative run: `task1_anticheat.ipynb` executed top-to-bottom (5-fold OOF on 90,816 labelled rows).

| Metric | Value |
|---|---|
| OOF ROC-AUC | **0.89278** |
| OOF PR-AUC (average precision) | **0.83465** |
| **OOF macro-F₂ @ tuned threshold 0.399** | **0.78122** |
| OOF macro-F₂ @ naive 0.5 | 0.76054 |
| F₂ legitimate (class 0) | 0.81879 |
| F₂ cheater (class 1) | 0.74364 |
| Accuracy / precision / recall at threshold | 0.7919 / 0.6808 / 0.7612 |

Confusion matrix at the operating point: TN 47,770 · FP 11,321 · FN 7,576 · TP 24,149.

Threshold stability: per-fold optima 0.376–0.408 (σ = 0.013); using the single global threshold costs only
0.0005 macro-F₂ versus per-fold thresholds, so it will transfer. Test predictions are 38.7 % positive versus 39.1 % OOF,
which confirms the OOF-calibrated threshold is behaving on the test matrix.

> The threshold gain (≈ **+0.021 macro-F₂** over naive 0.5) is free leaderboard score and the single most important
> post-processing step for this task.

## 7. Submission ledger

| Date | File | Commit | OOF macro-F₂ | Notes |
|---|---|---|---|---|
| 2026-11-13 | `Deliverable/submission.csv` | `dcba30f` | 0.78122 (OOF) | task1 only; other task columns intentionally blank — merge with teammates' task2–5 columns before submitting |

Convention: every time a submission is produced, add a row here with the **commit id that contains that exact file**
(`git log --oneline -- Deliverable/submission.csv`) so any leaderboard score can be traced back to code + data.

## 8. Open ideas (not yet tried, ranked by expected value)

1. **Repeated CV stack weights** — bag the hill-climb weights over 3 different fold seeds to reduce weight variance.
2. **Stacked meta-learner** (logistic regression on OOF scores + a few raw features) instead of linear hill-climb.
3. **Per-class recalibration** — Platt/isotonic on OOF, then re-optimise the threshold on calibrated scores.
4. **Noise-robust training** (co-teaching / loss down-weighting of OOF-contradicted rows) — worth one controlled test;
   the ceiling analysis in §5 row 14 predicts ≤ +0.001.
5. **GPU MLP ensemble member** — needs PyTorch; expected gain small, cost high.
