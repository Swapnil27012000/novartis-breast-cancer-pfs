novartis-breast-cancer-pfs/
├── PRD.md                           # Product Requirements Document (for Antigravity agents)
├── project-overview.txt             # Raw Kaggle competition overview, schema, and rules
├── README.md                        # Quickstart commands, CV results, and submission checklist
├── requirements.txt                 # Pinned local dependencies (lightgbm, xgboost, catboost, lifelines, scikit-survival, shap)
├── pyproject.toml                   # Pytest and linter configuration
│
├── data/                            # Raw competition dataset (19 CSV files, read-only)
│   ├── train.csv                    # 1,146 observational patients (STUDYTYPE=2), 295 cols
│   ├── test.csv                     # 6 local placeholder patients (replaced by ~920 on Kaggle rerun), 293 cols
│   ├── sample_submission.csv        # Expected submission schema (USUBJID, prediction)
│   ├── train/                       # Longitudinal & prior therapy records (Day <= 99)
│   │   ├── VS.csv                   # Vital signs (HRTRATE, DIABP, SYSBP, WEIGHT, HEIGHT)
│   │   ├── ECOG.csv                 # ECOG performance status (0-4)
│   │   ├── ECG.csv                  # 12-lead ECG recordings (QTCFTIME, QTINTERV, etc.)
│   │   ├── QS1.csv                  # EORTC QLQ-C30 QoL scores (SCORE1-3)
│   │   ├── QS2.csv                  # EORTC QLQ-BR23 breast-specific QoL scores (SCORE4-5)
│   │   ├── PriorMED.csv             # Prior systemic antineoplastic regimens
│   │   ├── PriorRAD.csv             # Prior radiotherapy courses
│   │   └── PriorSUR.csv             # Prior cancer-related surgeries
│   └── test/                        # Test longitudinal & prior therapy records (same 8 schemas)
│       ├── VS.csv
│       ├── ECOG.csv
│       ├── ECG.csv
│       ├── QS1.csv
│       ├── QS2.csv
│       ├── PriorMED.csv
│       ├── PriorRAD.csv
│       └── PriorSUR.csv
│
├── configs/
│   └── config.yaml                  # Paths, CV folds, random seeds, feature flags, model hyperparameters
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                # Dynamic CSV loader & schema/dtype validation
│   │   └── cleaner.py               # Outlier clipping (QTCFTIME), missingness handling, domain-shift filtering
│   ├── features/
│   │   ├── __init__.py
│   │   ├── baseline.py              # Patient-level demographics, AJCC stage, receptors, MedDRA/ATC aggregations
│   │   ├── longitudinal.py          # Day <= 99 trends, slopes, last-value, delta-from-baseline (VS, ECOG, ECG, QS1, QS2)
│   │   ├── prior_history.py         # PriorMED, PriorRAD, PriorSUR counts, recency, response & discontinuation encodings
│   │   └── pipeline.py              # Leak-free feature builder unified for train and dynamic test cohorts
│   ├── validation/
│   │   ├── __init__.py
│   │   ├── metrics.py               # Exact Domain-Stratified Harrell's C-index (lifelines wrapper)
│   │   └── splitter.py              # Stratified K-Fold (stratified by PROGRESS & discretized PROGRESSDAY)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cox_linear.py            # Penalized CoxPH / ElasticNet survival baseline (scikit-survival / lifelines)
│   │   ├── gbdt_survival.py         # LightGBM, CatBoost, and XGBoost survival/ranking models (Cox / AFT / pairwise)
│   │   └── ensemble.py              # Rank-averaging / out-of-fold C-index optimizer (shift-invariant)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── error_analysis.py        # Sub-cohort C-index diagnostics & synthetic STUDYTYPE=1 stress tests
│   │   └── interpretability.py      # SHAP values & permutation importance for early progression predictors
│   └── pipeline/
│       ├── __init__.py
│       ├── train.py                 # End-to-end OOF training, model artifact export, and metric logging
│       └── inference.py             # Offline inference script generating validated submission.csv
│
├── notebooks/
│   ├── 01_eda_and_schema_audit.ipynb       # Missingness, sparsity, STUDYTYPE=1 vs 2 shift analysis
│   ├── 02_feature_experiments.ipynb        # Longitudinal slope & PRO signal validation
│   └── 03_kaggle_submission.ipynb          # Self-contained offline Kaggle notebook (Internet OFF, <=9h)
│
├── tests/
│   ├── test_metrics.py              # Unit tests verifying C-index against lifelines edge cases & shift invariance
│   ├── test_domain_shift.py         # Stress tests simulating STUDYTYPE=1 missing ECG & active THERAPY5 columns
│   └── test_submission.py           # Schema, finite-value, ID alignment, and dynamic test sizing checks
│
├── artifacts/                       # Saved OOF predictions, trained fold models, SHAP reports (gitignored)
└── submission/
    └── submission.csv               # Generated final submission file