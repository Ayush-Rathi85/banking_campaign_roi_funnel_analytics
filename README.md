# Retail Banking Marketing Funnel, Campaign ROI & Propensity Analytics

**Author:** Ayush Rathi | M.Sc. Data Science, MAHE | [GitHub](https://github.com/Ayush-Rathi85) | [LinkedIn](https://linkedin.com/in/ayush-rathi04)  
**Data:** [UCI Bank Marketing Full Additional](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip) (41,188 outbound banking outreach records, May 2008 – Nov 2010; 20 pre-call/macro features + target)

## Key Findings (`outputs/metrics_manifest.json`)
| Metric | Value | Context |
| :--- | :---: | :--- |
| **Base Conversion Rate** | **11.27%** (4,640 / 41,188) | Prior-success retargeting reaches **65.11%** (**5.79×** cellular lift); cellular beats landline **2.8×** (`14.74%` vs `5.23%`) |
| **Chronological Propensity AUC** | **0.7439** (`Random Forest`, AP **0.5435**) | Out-of-time 80/20 split (`32,950` train May 2008–May 2009; `8,238` holdout May 2009–Nov 2010); Logistic Regression achieves `0.7445` AUC / `0.5171` AP |
| **Leakage Audit** | **0.8192** (duration) / **0.8135** (random split) | Post-call `duration` and random splitting across ECB Euribor regimes both artificially inflate AUC |
| **Holdout Decile Targeting** | **51.7%** Top-3 / **90.4%** Top-7 | Decile-1 converts at **64.68%** (**2.10×** holdout lift); Top-5 captures **74.4%** of conversions |
| **Campaign Profit Optimization** | **€186,832** holdout (**€934,115** scaled) | Dialing Top 70% (`€8`/call attempt, `€120` margin) beats 100% blanket dialing (**€162,912** / **€814,520**) by **+€23,920** (**+€119,594** scaled) |
| **Macro Euribor Elasticity** | **24.02%** vs. **4.83%** | Low-Euribor (<1.5%) regime converts **5.0×** higher than high-Euribor (>4.0%) periods |

## Repository Structure
- `src/pipeline.py` — End-to-end chronological 80/20 propensity pipeline, leakage audits, decile ROI optimization, SQLite star-schema builder, and SQL/JSON exporter
- `data/banking_marketing_roi.db` — 5-table relational SQLite database (`dim_prospects`, `fact_campaign_contacts`, `dim_macro_economy`, `fact_propensity_scores`, `ref_model_benchmarks`) with `split` tracking
- `sql/01..05*.sql` — 5 analytical SQL scripts (contact fatigue, retargeting lift, Euribor elasticity, monthly funnel, segment yield) exported to `outputs/sql_results/`
- `notebooks/` — 2 executed notebooks covering SQL/parquet EDA (`01_EDA_Funnel_Fatigue_and_Macro_Elasticity.ipynb`) and live chronological ML, SHAP, and profit curves (`02_LeakageFree_Propensity_ROI_and_SHAP.ipynb`)
- `bi_pack/` — 15 Power BI DAX measures, 12 Tableau `FIXED` LOD expressions, and schema documentation
- `dashboard/Banking_Campaign_ROI_Dashboard.html` — Interactive Plotly dashboard and outbound call-attempt profit simulator
- `presentation/Banking_Campaign_ROI_Deck.pptx` — 8-slide executive presentation
- `tests/` — Automated pipeline and warehouse verification tests

## How to Run
```bash
pip install -r requirements.txt
make run    # Executes src/pipeline.py, refreshes SQLite DB, SQL CSVs, and metrics_manifest.json
make test   # Runs pytest suite
make clean  # Removes cache artifacts
```

## Limitations & Scope
- Outbound contact records span May 2008 – Nov 2010 in sequential order without row-level timestamps; chronological splitting relies on dataset ordering (`contact_id`), and the post-May 2009 holdout coincides with ECB rate cuts (`30.83%` holdout base conversion vs `6.37%` train).
- Profit economics assume fixed unit assumptions (`€8` per call attempt and `€120` net margin per term deposit) that can be varied interactively in `dashboard/Banking_Campaign_ROI_Dashboard.html`.
