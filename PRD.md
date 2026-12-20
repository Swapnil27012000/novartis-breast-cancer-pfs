# Product Requirements Document (PRD): Novartis - Breast Cancer Progression Prediction

## 1. Executive Summary & Problem Statement
- **Project Goal:** Build a machine learning survival-ranking pipeline to predict relative risk of early disease worsening (Progression-Free Survival, PFS) in advanced breast cancer patients treated on Ribociclib-based regimens, using only baseline data and clinical records from the first 99 days of treatment.
- **Secondary Goal (Clinical Discovery):** Identify and quantify the strongest early-stage predictors of progression across demographics, tumor characteristics, adverse events, concomitant medications, vital signs, ECGs, prior therapies, and patient-reported outcomes (PROs).
- **Reference Document:** `project-overview.txt`
- **Dataset Location:** `./data/` (19 CSV files across root, `train/`, and `test/`).

---

## 2. Competition Constraints & Evaluation Criteria
1. **Evaluation Metric:** Domain-Stratified Harrell's Concordance Index (C-index), computed separately inside each `STUDYTYPE` stratum (`STUDYTYPE = 1` interventional trial, `STUDYTYPE = 2` observational registry) and averaged equally:
   - Stratum computation: `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`
   - Higher `prediction` = higher risk of progression = shorter expected `PROGRESSDAY`.
   - Because C-index is computed per stratum, predictions are invariant to monotonic or additive shifts *within* a stratum, making rank-based ensembling within strata natural and safe.
2. **Landmark Risk Set & Temporal Cutoff:**
   - All patients satisfy `PROGRESSDAY > 99`.
   - All longitudinal and event `*DAY` features end at `Day <= 99`. No post-Day-99 information exists or may be engineered.
3. **Kaggle Runtime & Environment Rules:**
   - Submissions run via a Kaggle Notebook with **Internet disabled** and **<= 9 hours** execution time (CPU or GPU).
   - Output file must be named `submission.csv` with exact columns `USUBJID,prediction` (finite float values, zero NaNs/Infs, matching `test.csv` IDs).
   - Local `test.csv` contains 6 synthetic placeholder rows (3 `STUDYTYPE=1`, 3 `STUDYTYPE=2`), which Kaggle replaces with ~920 hidden test patients (~574 `STUDYTYPE=2`, ~346 `STUDYTYPE=1`) during scoring. Code must read test tables dynamically without hardcoded row counts or IDs.

---

## 3. Critical Data & Domain-Shift Requirements
The pipeline MUST explicitly handle the following dataset properties documented in `project-overview.txt`:

1. **Train-to-Test Study Type Shift (`STUDYTYPE = 2` -> `STUDYTYPE = 1 & 2`):**
   - `train.csv` contains **only** 1,146 observational patients (`STUDYTYPE = 2`).
   - Hidden `test.csv` contains both `STUDYTYPE = 2` and `STUDYTYPE = 1`.
   - **Zero-variance alias columns in train:** `THERAPY5` and 59 other study-specific alias columns are all-zero in `train.csv` yet active for `STUDYTYPE = 1` in `test.csv`. Models must not fail on unseen non-zero values in these columns, and domain-robust feature representations must prevent reliance on `STUDYTYPE=2`-only artifacts.
   - **Systematic missingness in test:** `QRSINTERV` and `PRINTERV` in `ECG.csv` are always missing for `STUDYTYPE = 1`. The pipeline must either rely on `STUDYTYPE`-invariant ECG signals (`QTCFTIME`, `QTINTERV`, `RRINTERV`, `EGHEARTRAT`) or handle missingness cleanly without distribution collapse.
2. **Data Hygiene & Edge Cases:**
   - **Outliers:** Clip extreme unclipped outliers in `ECG.csv -> QTCFTIME` using clinically valid bounds (e.g., `[250, 700]` ms) while retaining an explicit outlier indicator flag.
   - **Sparse MedDRA/ATC Counts:** In `train.csv` / `test.csv`, `SAESOC_*`, `SAEHLG_*`, `CTCSOC_*`, `CTCHLG_*`, `MHSOC_*`, `MHHLG_*`, and `CMATC_*` are blank when total counts are zero (or when rare MedDRA terms were pruned during de-identification even if `SAECOUNT > 0`). Distinguish structural zeros (`COUNT == 0`) from pruned/unmapped events (`COUNT > 0` with blank sub-counts).
   - **Masked Prior Therapy Fields:** In `PriorMED.csv`, `PTMEDENDDAY`, `PTMEDBRESP`, and `PTMEDREAS` are blank when `PTMEDENDDAY > 99` (indicating ongoing therapy past Day 99). Engineer an explicit `is_ongoing_ptmed` feature from this masking pattern.
   - **Zero-Row Longitudinal Patients:** Patients may have 0, 1, or multiple rows in any of the 8 longitudinal/prior tables (`VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR`). Left-join all aggregations onto `USUBJID` cleanly.

---

## 4. Functional Requirements & Pipeline Architecture

### FR-1: Data Ingestion & Validation (`src/data/`)
- Load `train.csv`, `test.csv`, and all 16 sub-tables (`train/*.csv`, `test/*.csv`) dynamically.
- Enforce consistent dtypes and verify `USUBJID` integrity across all joins.
- Assert no feature `*DAY > 99` exists in any table.

### FR-2: Domain-Robust Feature Engineering (`src/features/`)
- **Baseline Clinical & Tumor Profile (`baseline.py`):**
  - Encode AJCC staging (`STAGEINIT`, `STAGEBSL`, stage progression `STAGEBSL - STAGEINIT`, time from initial diagnosis `-STAGEINITDAY`).
  - Receptor status combinations (`RECSTATUS[1-3]`), metastatic burden (`META`, `LOC`, sum and specific indicators of `METALOC[1-6]`), histological grade (`HISTGRAD`), age bracket (`AGEGROUP`), menopausal status (`MENOSTAT`).
  - Combination therapy encoding (`THERAPY[1-5]` count and active flags) and Ribociclib dose modification (`AEACNRIB`).
  - Safety & comorbidity summaries: ratios and entropy/concentration across `SAE*`, `CTC*`, `MH*`, and `CM*` MedDRA/ATC groupings, plus pruned-SAE indicators.
- **Longitudinal Trajectories (`longitudinal.py`):**
  - For `VS.csv` (`HRTRATE`, `DIABP`, `SYSBP`, `WEIGHT`, BMI derived from `WEIGHT`/`HEIGHT`), `ECOG.csv` (`ECOG`), `ECG.csv` (`QTCFTIME`, `QTINTERV`, `QTINTERCAT`, `RRINTERV`, `EGHEARTRAT`), `QS1.csv` (`SCORE1-3`), and `QS2.csv` (`SCORE4-5`):
    - Compute baseline value (`DAY <= 0`), last observed value (`DAY <= 99`), delta (`last - baseline`), min, max, mean, std, linear trajectory slope over `DAY`, and measurement frequency/density (accounting for denser visit schedules in `STUDYTYPE = 1` vs `STUDYTYPE = 2`).
    - Normalize visit-count features or use rate-per-day / last-observation features so denser clinical trial monitoring (`STUDYTYPE = 1`) does not artificially skew risk scores.
- **Prior Treatment History (`prior_history.py`):**
  - `PriorMED.csv`: Total prior systemic lines, time since last regimen end, prior progression-induced discontinuation count (`PTMEDREAS == 1`), best response summary (`PTMEDBRESP`), clinical setting counts (`PTMEDSET`), and ongoing-past-Day-99 flag.
  - `PriorRAD.csv` & `PriorSUR.csv`: Prior radiotherapy course count, brain/thorax/lymph-node/breast irradiation flags (`RADIOLOC`), surgery count, recency (`SURGERYDAY`), and post-surgical residual disease status (`SURGERYRESIDIS`).

### FR-3: Validation Strategy (`src/validation/`)
- Implement exact competition metric (`Domain-Stratified Harrell's C-index`) verified against `lifelines.utils.concordance_index`.
- Use 5-fold (or repeated 5-fold) Stratified K-Fold cross-validation stratified jointly on `PROGRESS` and binned `PROGRESSDAY` quantiles.
- **Domain-Shift Robustness Suite (`test_domain_shift.py`):** Evaluate every candidate model on:
  1. Standard OOF `STUDYTYPE = 2` C-index.
  2. Simulated `STUDYTYPE = 1` OOF stress test (masking `QRSINTERV`/`PRINTERV`, simulating denser longitudinal visit sampling, and perturbing study-specific sparse indicators) to ensure generalization to the hidden `STUDYTYPE = 1` stratum.

### FR-4: Modeling & Ensembling (`src/models/`)
- Train diverse survival-ranking model families:
  1. **Penalized Cox Proportional Hazards / Survival Linear Models** (`scikit-survival` / `lifelines`) on imputed, scaled clinical + trajectory features.
  2. **Gradient Boosted Survival/Ranking Models:** LightGBM (`cox` / `lambdarank` / AFT), CatBoost (`Cox` / `SurvivalExpectation`), and XGBoost (`survival:cox` / `survival:aft`).
  3. **Tabular Foundation / Neural Survival Baseline (Optional offline):** TabPFN v2 (with pre-downloaded weights attached as a Kaggle dataset for offline use) or DeepSurv MLP if hardware/runtime permits.
- **Shift-Invariant Ensembling:** Combine model predictions within each `STUDYTYPE` stratum using rank-averaging or power-scaled rank blending (`scipy.stats.rankdata(pred) / len(pred)`), preserving exact intra-stratum concordance while neutralizing scale differences across models and study types.

### FR-5: Interpretability & Clinical Insights (`src/evaluation/`)
- Generate out-of-fold SHAP feature importance and survival partial dependence plots identifying the top early predictors of progression (e.g., Day-99 ECOG worsening, QoL `SCORE1-5` trajectories, weight loss, prior progression-induced discontinuation, metastatic sites, and Ribociclib dose actions).

---

## 5. Non-Functional Requirements & Acceptance Criteria
- **Determinism:** Fixed random seeds across CV splits, feature pipelines, and model training.
- **Runtime:** Full end-to-end training + inference must execute in **< 30 minutes** on local hardware (4GB VRAM / CPU) and **< 2 hours** in the offline Kaggle Notebook (well under the 9-hour limit).
- **Automated Verification (`pytest`):**
  - `test_metrics.py`: Matches `lifelines.utils.concordance_index` to `1e-12` precision; confirms shift invariance across `STUDYTYPE` strata.
  - `test_domain_shift.py`: Verifies zero crashes or NaN outputs when `QRSINTERV`/`PRINTERV` are 100% NaN and `THERAPY5` + 59 alias columns contain non-zero values.
  - `test_submission.py`: Confirms `submission.csv` has exact columns `['USUBJID', 'prediction']`, row count matching `test.csv` dynamically, no duplicate/missing IDs, and 100% finite numeric predictions.

---

## 6. Milestones & Execution Plan for Antigravity
1. **Milestone 1 — Scaffolding & EDA Audit:** Set up directory structure, implement `loader.py` and `metrics.py`, run `01_eda_and_schema_audit.ipynb` to catalog all 295 columns and the 60 zero-in-train columns.
2. **Milestone 2 — Baseline End-to-End Pipeline:** Build `baseline.py` + `cox_linear.py` + `gbdt_survival.py` (LightGBM Cox) + `inference.py`, pass all `pytest` checks, and verify a valid end-to-end submission on Kaggle.
3. **Milestone 3 — Longitudinal & Prior-Therapy Feature Engineering:** Add `longitudinal.py` and `prior_history.py` with visit-density normalization and `STUDYTYPE = 1` stress testing.
4. **Milestone 4 — Multi-Model Ensembling & Clinical Interpretability:** Add CatBoost/XGBoost survival models, optimize intra-stratum rank ensembling, extract SHAP clinical driver analysis, and finalize `03_kaggle_submission.ipynb`.