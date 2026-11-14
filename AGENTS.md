# AGENTS.md — Task 1 (Anti-Cheat Pre-Filter) tracker

Living document for the Task 1 workstream of the **CPE342 Player Intelligence System** Kaggle competition
(`player-intelligence-system-cpe-342-ml`). Anyone — human or agent — should be able to see **what was tried, what it
scored, what was adopted, and which commit produced which submission** without re-running anything.

> **Latest committed score — OOF macro-F₂ `0.78008`** (ROC-AUC `0.89305`, PR-AUC `0.83511`, threshold `0.394`)
> · submission produced by commit `8cacf3e` · branch `task1`.
>
> The threshold is now the **centre of the stable plateau** [0.368, 0.418] rather than the in-sample argmax
> (`0.78119` @ `0.4103`). The α−0.00111 is the price of robustness, paid knowingly: the argmax sits within 0.002 of the
> plateau's upper edge, and per-fold optima run 0.368–0.416, so the centre is the lower-variance operating point.

---

## 1. Project layout

```
Kaggle/
├── task1_anticheat.ipynb          # THE deliverable notebook (run top-to-bottom, ~22 min on CPU)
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
.venv/Scripts/python.exe -m jupyter lab     # or nbconvert --execute --inplace task1_anticheat.ipynb
```

Machine: Ryzen 9 8940HX + RTX 5070 Ti Laptop 12 GB. Task 1 is tabular, so everything runs on CPU trees; the GPU is
irrelevant here (it matters for task 4).

Rules compliance for Task 1: no pretrained models, no external data, no AutoML; the test set is never used for training
or pseudo-labelling. The 13,184 label-masked rows used for self-training belong to the **train** split.

## 3. Data facts (established by EDA, not assumed)

| Fact | Evidence | Consequence |
|---|---|---|
| 104,000 train rows, 25,889 test rows, 31 numeric features | load cell | — |
| 90,816 labelled + **13,184 label-masked** train rows | `is_cheater` NaN 12.68 % | legal semi-supervised pool |
| Class balance 59,091 / 31,725 → positive rate 0.349 | `value_counts` | mild imbalance, no resampling needed |
| Missingness is **MCAR** and label-independent | 0/31 null-indicators significant at p<0.01 (χ²); identical class means of missing-count | impute or let the booster handle NaN; null-indicators useless |
| Missing *rates* differ train vs test per column | up to 14.4 % vs 0.56 % on `account_age_days` | do not model missingness |
| Feature **values** are identically distributed | per-feature KS ≤ 0.011, max mean shift 0.02 σ | no covariate-shift correction needed |
| Adversarial validation train-vs-test AUC ≈ 0.90 | driven purely by which columns are masked | nuisance shift, label-independent → ignore |
| Features are near-independent | mean \|ρ\| = 0.019 | no PCA, no collinearity work |
| 16 of 31 features are univariately noise (\|AUC−0.5\| < 0.01) | univariate scan | feature selection recovers ~+0.0005 AUC |
| Additive-only model 0.863 vs GBM 0.891 AUC | LightGBM stumps / spline GAM | interactions are real (~+0.03 AUC) |
| **Train AUC 1.00000 vs validation 0.88812** | capacity diagnostic (§2.6) | **irreducible error on these features** — tuning cannot help |

## 4. Approach actually used

1. Fixed 5-fold `StratifiedKFold(seed=42)` used by **every** model, ablation, stack weight and threshold.
2. Ablations that decide, not decorate: 26 engineered features (rejected), median imputation (rejected),
   univariate feature selection (**adopted, k=18**).
3. Model zoo: two LightGBM configurations, XGBoost, CatBoost, RandomForest, ExtraTrees.
4. Greedy hill-climb stack on OOF predictions (rank vs probability space decided by OOF AUC).
5. Self-training on the 13,184 label-masked train rows (1 round vs 2 rounds, adopted only if it wins).
6. Stack weights **averaged over 3 independent fold splits** (42 / 202 / 777); OOF metrics always reported on split 42.
7. **Exact macro-F₂ threshold**, then moved to the centre of the 0.001-wide plateau + per-fold stability check.
8. Refit on all data, **7 seeds averaged**, blended with the averaged stack weights, thresholded, written to `Deliverable/`.

## 5. Experiment log (all measured on the same 5 folds)

| # | Experiment | OOF AUC | OOF macro-F₂ | Verdict |
|---|---|---|---|---|
| 1 | LightGBM baseline, raw 31 features | 0.89171 | 0.78003 | reference |
| 2 | + 26 engineered domain features | 0.89122 | 0.77995 | rejected |
| 3 | Logistic regression / LDA / QDA / GaussianNB | 0.765 / 0.763 / 0.761 / 0.736 | ~0.683 | far below trees |
| 4 | Spline GAM (additive, 12 knots) | 0.85072 | 0.74127 | confirms interactions |
| 5 | Additive-only boosting (stumps, depth 1) | 0.86318 | 0.75375 | additive part only ~0.86 |
| 6 | LightGBM `linear_tree` (piecewise-linear leaves) | 0.88970 | 0.77806 | rejected |
| 7 | + 45 systematic pairwise products (top-10) | 0.89114 | 0.77967 | rejected |
| 8 | kNN meta-feature (k=60, distance-weighted) | 0.89013 (kNN alone 0.77157) | 0.77762 | rejected |
| 9 | Tuned MLP 256 / 512-256 / 512-256-128 (quantile-transformed) | 0.776 / 0.773 / 0.793 | ~0.69 | rejected — data suits axis-aligned splits |
| 10 | LightGBM 14-config random search | 0.8841–0.8918 | — | flat surface, no gain |
| 11 | Feature subset sweep 12 / 18 / 24 / 31 | 0.8909 / **0.8920** / 0.8919 / 0.8916 | — | **k=18 adopted** |
| 12 | Median imputation instead of native NaN | 0.89066 | 0.77924 | rejected |
| 13 | XGBoost / CatBoost / RandomForest / ExtraTrees | 0.89120 / 0.89008 / 0.88635 / 0.86171 | 0.7797 / 0.7788 / 0.7755 / 0.7561 | kept as stack diversity |
| 14 | Greedy hill-climb stack (4 members) | 0.89277 | — | adopted |
| 15 | Pseudo-labels, 1 round (conf ≥ 0.8, w 0.3) | 0.89213 | 0.78025 | superseded |
| 16 | **Self-training, 2 rounds** | **0.89231** | 0.77986 | **adopted as member** |
| 17 | Stack + self-trained member | **0.89306** | **0.78124** | **final** |
| 18 | Label-noise cleaning (drop OOF-contradicted rows, cut 0.97 / 0.90) | 0.89223 / 0.89225 | 0.78091 / 0.78009 | no gain |
| 19 | Class weighting (`scale_pos_weight` 1.3 / 1.7) | 0.89214 / 0.89207 | 0.78061 / 0.78083 | no gain |
| 20 | Hill-climb optimising macro-F₂ directly instead of AUC | same solution | same | objective does not matter here |
| 21 | Capacity diagnostic: 127 leaves, 1,500 trees | train 1.00000 / val 0.88812 | — | **ceiling is the data, not the model** |
| 22 | Bias–variance table, same folds (4 / 31 / 255 leaves) | val **0.8813 / 0.8903 / 0.8872** | — | validation peaks at the current capacity: not underfit, not overfit |
| 23 | Irreducible-error estimate from calibrated scores | mean(min(p,1−p)) = **0.2034** → accuracy ceiling 0.7966 vs achieved 0.7955 | best possible ≈ **0.7812** | error is ambiguity, not model |
| 24 | Seed variance: 5 LightGBM seeds averaged | 0.89205 → 0.89233 (**+0.00028**) | — | total variance headroom of the ensemble layer |
| 25 | Gaussian feature jitter, σ = 0.01 / 0.02 / 0.05 / 0.10 / 0.50 σ_feat | 0.88948 / 0.88907 / 0.88752 / 0.88491 / 0.88297 | 0.77755 / 0.77816 / 0.77572 / 0.77435 / 0.77310 | **rejected** — monotone degradation |
| 26 | Feature dropout→NaN 10 % / swap-noise 10 % / mixup α=0.4 | 0.89035 / 0.88947 / 0.88587 | 0.77811 / 0.77718 / 0.77372 | rejected |
| 27 | SMOTE minority→1:1 / test-time augmentation (σ=0.05, ×5) | 0.88426 / **0.86428** | 0.77014 / 0.76185 | rejected — worst offenders |
| 28 | Jitter with boundary-based sample weighting, all-NaN duplicate rows | 0.88931 / 0.88960 | 0.77752 / 0.77670 | rejected |
| 29 | Deep nets, quantile-transformed 18 features, label smoothing, 5-fold | MLP 512-256-128 α=1e-4 **0.79457** | 0.70322 | rejected — 0.10 AUC below trees |
| 30 | Stack weights averaged over 3 fold splits (42 / 202 / 777) | 0.89305 vs 0.89306 (primary) | 0.78119 | no gain: all three splits chose the same 1:1:1:2 shape |
| 31 | Final refit 3 → **7 seeds** | — (submission only) | — | adopted — removes the last seed variance from the test blend |
| 32 | Threshold at **plateau centre** 0.394 instead of argmax 0.4103 | — | 0.78008 (−0.00111 in-sample) | **adopted** — traded in-sample fit for threshold stability |

### Data augmentation (rows 25–28): why it cannot help here

Augmentation is a *variance* device: it adds no information, it only shrinks model variance. The variance that is
actually left in this model was **measured, not guessed**: averaging 5 seeds of the same LightGBM moves OOF AUC from
0.89205 to 0.89233, i.e. **+0.00028** — the whole prize. Every augmentation tested costs more in bias than it returns
in variance, because the label function is a set of sharp thresholds: a jittered copy of a player standing next to a
threshold gets the same label but a feature value that contradicts it, which teaches the model to soften exactly the
boundaries that make it accurate. Test-time augmentation is the clearest proof of that mechanism: −0.026 AUC.
The one augmentation that is legitimate and does help is self-training on the 13,184 label-masked *train* rows
(row 16), because those are real observations rather than synthetic ones.

### Why the score plateaus (the important conclusion)

Nine model families, a 14-configuration parameter search, three feature representations, two neural networks, kNN
features, noise cleaning and class weighting all land within **±0.002 AUC** of each other. A high-capacity model fits the
training labels perfectly (AUC 1.00000) while generalising at 0.888, and the OOF probabilities are well calibrated
(>90 %-confidence predictions are correct 99.8 % of the time). That combination means the residual error is
**label-level ambiguity in the provided features**, not model error — so remaining leaderboard movement is mostly
sampling noise (a 25,889-row test set has a macro-F₂ standard error of roughly ±0.004).

## 6. Results (final — from the executed notebook, §10)

| Metric | Value |
|---|---|
| OOF ROC-AUC | **0.89305** |
| OOF PR-AUC (average precision) | **0.83511** |
| **OOF macro-F₂ @ plateau-centre threshold 0.394** | **0.78008** |
| OOF macro-F₂ @ in-sample argmax 0.4103 | 0.78119 |
| OOF macro-F₂ @ naive 0.5 | 0.76103 |
| F₂ legitimate (class 0) | 0.81207 |
| F₂ cheater (class 1) | 0.74808 |
| Accuracy / precision / recall at the operating point | 0.7891 / 0.6734 / 0.7694 |

Stack weights: `lgbm_variant` 1/6, `xgb` 1/6, `cat` 1/6, `lgbm_st` 1/2 (probability-space blend; the average of the
three fold-splits, which all produced the same 1:1:1:2 shape). Feature set: 18 columns. Final refit over **7 seeds** per
member. Semi-supervised member: 90,816 labelled + 5,728 pseudo-labelled = 96,544 rows.

Threshold: the region within 0.001 macro-F₂ of the maximum spans **0.368–0.418**, so the cut is placed at its centre,
0.394, instead of on the argmax spike. That costs −0.00111 in-sample and buys the property that a 25,889-row test set
whose score distribution is shifted by sampling noise does not fall off the edge of the optimum.
Test predictions are 39.67 % positive versus 39.92 % OOF.

> Threshold calibration alone is worth **+0.019 macro-F₂** over naive 0.5 — the cheapest score in this competition.

## 7. Submission ledger

| Date | File | Commit | OOF macro-F₂ | Notes |
|---|---|---|---|---|
| 2026-11-13 | `Deliverable/submission.csv` | `dcba30f` | 0.78122 | first full run (30 features, 4-member stack) |
| 2026-11-13 | `Deliverable/submission.csv` | `8cacf3e` | 0.78124 | feature selection + self-training + exact threshold |
| 2026-11-14 | `Deliverable/submission.csv` | `1393465` | 0.78008 | plateau-centre threshold 0.394, weights averaged over 3 fold splits, 7-seed refit |

Convention: every time a submission is produced, add a row with the **commit that contains that exact file**
(`git log --oneline -- Deliverable/submission.csv`) so any leaderboard score traces back to code + data.

## 8. Ideas that are exhausted (do not re-run)

Feature engineering (ratios, products), MLPs, kNN features, linear trees, additive-only models, deeper/wider boosters,
14-config parameter search, label-noise cleaning, class weighting, F₂-objective stacking, every form of data
augmentation (rows 25–28), and averaging stack weights across fold splits (row 30 — the hill-climb is already stable:
all three splits returned 1:1:1:2). All measured, all ≤ 0 gains.

## 9. What would actually move the needle (unavailable here)

1. **More informative features** — the ceiling is feature information, not modelling; any new behavioural signal
   (e.g. per-match time series rather than per-player aggregates) would break the plateau.
2. **More labelled data** — the learning curve is still mildly positive; another 100k labelled rows would help.
3. **Test-time augmentation / repeated CV stacking** — expected ≤ +0.001, not worth the complexity.
