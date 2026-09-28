# Data Dictionary & Star Schema — Retail Banking Campaign ROI Analytics

## Relational SQLite Schema (`data/banking_marketing_roi.db`)
The warehouse stores all 41,188 outbound retail banking records (May 2008 – Nov 2010) in a 5-table relational schema:

| Table | Rows | Grain | Key Columns & Purpose |
| :--- | ---: | :--- | :--- |
| `dim_prospects` | 41,188 | 1 row / contact | Customer demographics (`contact_id`, `age`, `age_band`, `job`, `marital`, `education`, `default`, `housing`, `loan`) |
| `fact_campaign_contacts` | 41,188 | 1 row / contact | Channel, month, day of week, call attempts (`campaign`), `pdays`, `previous`, `poutcome`, `was_prev_contacted`, `duration` (post-call audit only), `converted`, and `split` (`train` / `test`) |
| `dim_macro_economy` | 41,188 | 1 row / contact | 5 macroeconomic indicators (`contact_id`, `emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `euribor3m`, `nr_employed`, `euribor_regime`) |
| `fact_propensity_scores` | 41,188 | 1 row / contact | Pre-call propensity scores and targeting tiers (`contact_id`, `split`, `converted`, `pred_propensity`, `target_tier`: `Priority`, `Nurture`, `Suppress`) |
| `ref_model_benchmarks` | 4 | 1 row / model | Chronological 80/20 holdout evaluation (`model`, `roc_auc`, `avg_prec`, `precision`, `recall`, `f1`, `train_sec`) |

## Validation Split & Anti-Leakage Guardrails
- **Chronological 80/20 Out-of-Time Split (`split` column):**
  - `train` (`n = 32,950`, May 2008 – May 2009, 6.37% base conversion): used for all preprocessing fits, hyperparameter selection, and threshold tuning.
  - `test` (`n = 8,238`, May 2009 – Nov 2010, 30.83% base conversion): held-out out-of-time evaluation window after ECB Euribor rate cuts.
- **Post-Call `duration` Exclusion:** Call `duration` is unknown prior to dialing and leaks the subscription outcome. Including `duration` artificially inflates chronological ROC-AUC from **0.7439** (`Random Forest`, Avg Precision **0.5435**) to **0.8192**.
- **Random-Split Macro Leakage Audit:** A naive stratified random 75/25 split leaks future low-Euribor periods into training and artificially inflates ROC-AUC to **0.8135**. All production propensity scores (`fact_propensity_scores`), SHAP attributions, and ROI curves use strict chronological splitting and pre-call features only.
