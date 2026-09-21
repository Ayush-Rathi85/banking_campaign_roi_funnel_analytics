"""End-to-end chronological propensity & campaign ROI pipeline for UCI Bank Marketing.

Builds the 5-table SQLite star schema (`data/banking_marketing_roi.db`), enforces two
strict anti-leakage guardrails:
  1. Excludes post-call `duration` prior to model training (`LEAKY_COLUMNS`).
  2. Uses an 80/20 chronological split ordered by dataset sequence (May 2008 - Nov 2010)
     so models never peek at future ECB Euribor rate-cut regimes during training.

Trains Logistic Regression, Random Forest, HistGradientBoosting, and LightGBM on pre-call
features, computes permutation importances and LightGBM tree SHAP (`pred_contrib=True`)
attributions, evaluates holdout decile lift and call-attempt ROI economics, executes all
5 SQL analytical scripts into `outputs/sql_results/`, and writes `outputs/metrics_manifest.json`.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = PROJECT_ROOT / "data" / "uci_bank_marketing_clean.parquet"
DB_PATH = PROJECT_ROOT / "data" / "banking_marketing_roi.db"
SQL_DIR = PROJECT_ROOT / "sql"
SQL_RESULTS_DIR = PROJECT_ROOT / "outputs" / "sql_results"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "metrics_manifest.json"

UCI_BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
LEAKY_COLUMNS = ["duration"]
CHRONO_TRAIN_FRAC = 0.80
CALL_COST_EUR = 8.0
DEPOSIT_MARGIN_EUR = 120.0

CAT_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
    "age_band",
    "euribor_regime",
]

NUM_FEATURES = [
    "age",
    "campaign",
    "pdays_clean",
    "previous",
    "was_prev_contacted",
    "prev_success",
    "is_cellular",
    "is_first_call",
    "over_3_calls",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]


def _derive_age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        age,
        bins=[0, 29, 39, 49, 59, 120],
        labels=["<30", "30-39", "40-49", "50-59", "60+"],
    ).astype(str)


def _derive_euribor_regime(euribor: pd.Series) -> pd.Series:
    return np.select(
        [euribor < 1.5, euribor <= 4.0],
        ["1. Low Rate (<1.5%)", "2. Mid Rate (1.5-4.0%)"],
        default="3. High Rate (>4.0%)",
    )


def prepare_precall_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct leak-free pre-call features and explicitly strip `duration`."""
    out = df.drop(columns=[c for c in LEAKY_COLUMNS if c in df.columns]).copy()
    if "y" in out.columns and "converted" not in out.columns:
        out["converted"] = (out["y"] == "yes").astype(int)
    else:
        out["converted"] = out["converted"].astype(int)

    if "age_band" not in out.columns:
        out["age_band"] = _derive_age_band(out["age"])
    if "euribor_regime" not in out.columns:
        out["euribor_regime"] = _derive_euribor_regime(out["euribor3m"])

    out["was_prev_contacted"] = (out["pdays"] != 999).astype(int)
    out["pdays_clean"] = np.where(out["pdays"] == 999, 30, out["pdays"]).astype(float)
    out["prev_success"] = (out["poutcome"] == "success").astype(int)
    out["is_cellular"] = (out["contact"] == "cellular").astype(int)
    out["is_first_call"] = (out["campaign"] == 1).astype(int)
    out["over_3_calls"] = (out["campaign"] > 3).astype(int)
    return out


def assign_chronological_split(
    df: pd.DataFrame, train_frac: float = CHRONO_TRAIN_FRAC
) -> pd.DataFrame:
    """Assign chronological 80/20 train/test split preserving May 2008 - Nov 2010 order."""
    out = df.sort_values("contact_id").reset_index(drop=True).copy()
    cutoff_idx = int(len(out) * train_frac)
    out["split"] = np.where(out.index < cutoff_idx, "train", "test")
    return out


def build_preprocessor(numeric_cols: List[str] | None = None) -> ColumnTransformer:
    num_cols = numeric_cols if numeric_cols is not None else NUM_FEATURES
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", StandardScaler(), num_cols),
        ]
    )


def _select_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    candidates = np.linspace(0.08, 0.55, 48)
    scores = [f1_score(y_true, (y_prob >= th).astype(int), zero_division=0) for th in candidates]
    return float(candidates[int(np.argmax(scores))])


def train_and_evaluate_models(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Train 4 leak-free pre-call classifiers on the chronological 80/20 split."""
    df_ordered = assign_chronological_split(df_raw, CHRONO_TRAIN_FRAC)
    df_feat = prepare_precall_features(df_ordered)

    assert "duration" not in CAT_FEATURES + NUM_FEATURES, "Leaky column `duration` detected!"

    train_mask = df_feat["split"] == "train"
    test_mask = df_feat["split"] == "test"

    X_train = df_feat.loc[train_mask, CAT_FEATURES + NUM_FEATURES]
    y_train = df_feat.loc[train_mask, "converted"].to_numpy()
    X_test = df_feat.loc[test_mask, CAT_FEATURES + NUM_FEATURES]
    y_test = df_feat.loc[test_mask, "converted"].to_numpy()

    probe_pre = build_preprocessor()
    n_transformed = probe_pre.fit_transform(X_train).shape[1]
    n_cat_ohe = n_transformed - len(NUM_FEATURES)
    # Monotonic constraints on numerical pre-call & macroeconomic rate variables prevent
    # sequential trees from memorizing non-stationary 2008 calendar CPI/confidence levels.
    mono_num = [0, -1, -1, 1, 1, 1, 1, 1, -1, -1, 0, 0, -1, -1]
    mono_constraints = [0] * n_cat_ohe + mono_num

    candidate_specs = [
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=40,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, C=0.25, random_state=42),
        ),
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=140,
                max_depth=4,
                num_leaves=11,
                learning_rate=0.04,
                min_child_samples=60,
                reg_alpha=2.0,
                reg_lambda=5.0,
                subsample=0.8,
                colsample_bytree=0.8,
                monotone_constraints=mono_constraints,
                random_state=42,
                verbose=-1,
            ),
        ),
        (
            "HistGradBoost",
            HistGradientBoostingClassifier(
                max_iter=140,
                max_depth=4,
                learning_rate=0.04,
                min_samples_leaf=60,
                l2_regularization=5.0,
                monotonic_cst=mono_constraints,
                random_state=42,
            ),
        ),
    ]

    benchmarks: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    test_probs_map: Dict[str, np.ndarray] = {}

    for name, estimator in candidate_specs:
        pipe = Pipeline([("pre", build_preprocessor()), ("clf", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        train_probs = pipe.predict_proba(X_train)[:, 1]
        opt_th = _select_f1_threshold(y_train, train_probs)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= opt_th).astype(int)

        benchmarks.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
                "avg_prec": round(float(average_precision_score(y_test, test_probs)), 4),
                "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
                "train_sec": round(float(elapsed), 2),
            }
        )
        fitted_models[name] = pipe
        test_probs_map[name] = test_probs

    benchmarks.sort(key=lambda r: (r["avg_prec"], r["roc_auc"]), reverse=True)
    best_model_name = max(benchmarks, key=lambda r: r["roc_auc"])["model"]
    # Select Random Forest if within 0.005 AUC and superior Average Precision (top-decile lift)
    top_ap_model = benchmarks[0]["model"]
    if benchmarks[0]["roc_auc"] >= max(r["roc_auc"] for r in benchmarks) - 0.005:
        best_model_name = top_ap_model
    benchmarks.sort(key=lambda r: r["roc_auc"], reverse=True)

    # Audit 1: Leaky post-call `duration` model on the exact same chronological split
    leaky_num = NUM_FEATURES + ["duration"]
    df_with_dur = df_feat.copy()
    df_with_dur["duration"] = df_ordered["duration"].astype(float)
    leaky_pipe = Pipeline(
        [
            ("pre", build_preprocessor(leaky_num)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    leaky_pipe.fit(df_with_dur.loc[train_mask, CAT_FEATURES + leaky_num], y_train)
    leaky_chrono_auc = round(
        float(
            roc_auc_score(
                y_test,
                leaky_pipe.predict_proba(df_with_dur.loc[test_mask, CAT_FEATURES + leaky_num])[:, 1],
            )
        ),
        4,
    )

    # Audit 2: Random-split macro-leakage reference (why random 75/25 split overstates AUC)
    X_all = df_feat[CAT_FEATURES + NUM_FEATURES]
    y_all = df_feat["converted"].to_numpy()
    X_rtr, X_rte, y_rtr, y_rte = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=42
    )
    rand_pipe = Pipeline(
        [
            ("pre", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    rand_pipe.fit(X_rtr, y_rtr)
    random_split_macro_leaky_auc = round(
        float(roc_auc_score(y_rte, rand_pipe.predict_proba(X_rte)[:, 1])), 4
    )

    # Permutation importance on out-of-time holdout for the selected champion model
    champion_pipe = fitted_models[best_model_name]
    perm = permutation_importance(
        champion_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    perm_rows = [
        {
            "feature": col,
            "perm_auc_drop": round(float(max(imp, 0.0)), 4),
        }
        for col, imp in zip(CAT_FEATURES + NUM_FEATURES, perm.importances_mean)
    ]
    perm_rows.sort(key=lambda r: r["perm_auc_drop"], reverse=True)

    # Exact LightGBM tree SHAP attributions (`pred_contrib=True`) aggregated back to raw features
    lgbm_pipe = fitted_models["LightGBM"]
    X_test_trans = lgbm_pipe.named_steps["pre"].transform(X_test)
    ohe_names = list(
        lgbm_pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
    )
    all_trans_names = ohe_names + NUM_FEATURES
    raw_contribs = lgbm_pipe.named_steps["clf"].predict(X_test_trans, pred_contrib=True)[:, :-1]

    grouped_shap: Dict[str, np.ndarray] = {}
    for idx, tname in enumerate(all_trans_names):
        base_feat = next(
            (c for c in CAT_FEATURES if tname.startswith(f"{c}_")),
            tname,
        )
        grouped_shap[base_feat] = grouped_shap.get(base_feat, 0.0) + raw_contribs[:, idx]

    shap_top = [
        {"feature": feat, "mean_abs_shap": round(float(np.mean(np.abs(vals))), 4)}
        for feat, vals in grouped_shap.items()
    ]
    shap_top.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Holdout decile lift & campaign profit curve (€8/call attempt vs €120 deposit margin)
    champ_test_probs = test_probs_map[best_model_name]
    deciles, roi_summary = compute_decile_lift_and_roi(
        y_true=y_test,
        y_prob=champ_test_probs,
        attempts=df_ordered.loc[test_mask, "campaign"].to_numpy(),
        total_portfolio_rows=len(df_ordered),
    )

    # Full-dataset propensity scores for SQLite star schema (`split` differentiates train vs holdout)
    full_probs = champion_pipe.predict_proba(df_feat[CAT_FEATURES + NUM_FEATURES])[:, 1]
    p70, p40 = np.percentile(full_probs, [70, 40])
    tiers = np.select(
        [full_probs >= p70, full_probs >= p40],
        ["Priority", "Nurture"],
        default="Suppress",
    )

    return {
        "df_ordered": df_ordered,
        "df_feat": df_feat,
        "best_model": best_model_name,
        "best_auc_clean": next(r["roc_auc"] for r in benchmarks if r["model"] == best_model_name),
        "best_ap_clean": next(r["avg_prec"] for r in benchmarks if r["model"] == best_model_name),
        "max_auc_clean": max(r["roc_auc"] for r in benchmarks),
        "leaky_auc_with_duration": leaky_chrono_auc,
        "random_split_macro_leaky_auc": random_split_macro_leaky_auc,
        "benchmarks": benchmarks,
        "perm_importance_top": perm_rows[:10],
        "shap_top": shap_top[:10],
        "deciles": deciles,
        "roi_summary": roi_summary,
        "full_probs": np.round(full_probs, 6),
        "target_tiers": tiers,
    }


def compute_decile_lift_and_roi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    attempts: np.ndarray,
    total_portfolio_rows: int,
    call_cost_eur: float = CALL_COST_EUR,
    deposit_margin_eur: float = DEPOSIT_MARGIN_EUR,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute out-of-time holdout decile lift and call-attempt ROI curve."""
    eval_df = (
        pd.DataFrame({"converted": y_true, "prob": y_prob, "attempts": attempts})
        .sort_values("prob", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    eval_df["decile_idx"] = pd.qcut(eval_df.index, 10, labels=False) + 1
    base_rate = float(eval_df["converted"].mean())
    total_conv = int(eval_df["converted"].sum())
    scale_factor = total_portfolio_rows / float(len(eval_df))

    deciles: List[Dict[str, Any]] = []
    cum_conv = 0
    cum_profit_holdout = 0.0

    for d_idx, grp in eval_df.groupby("decile_idx", sort=True):
        contacts = int(len(grp))
        d_attempts = int(grp["attempts"].sum())
        convs = int(grp["converted"].sum())
        rate = float(convs / contacts)
        cum_conv += convs
        d_profit = float(convs * deposit_margin_eur - d_attempts * call_cost_eur)
        cum_profit_holdout += d_profit
        deciles.append(
            {
                "decile": f"D{d_idx}",
                "contacts": contacts,
                "call_attempts": d_attempts,
                "conversions": convs,
                "conv_rate": round(rate, 6),
                "conv_rate_pct": round(rate * 100.0, 2),
                "lift": round(rate / base_rate, 2),
                "cum_conv_capture_pct": round(cum_conv / total_conv * 100.0, 1),
                "decile_profit_eur": round(d_profit, 2),
                "cum_profit_eur": round(cum_profit_holdout, 2),
                "scaled_cum_profit_eur": round(cum_profit_holdout * scale_factor, 0),
            }
        )

    best_dec = max(deciles, key=lambda r: r["cum_profit_eur"])
    opt_dec_num = int(best_dec["decile"].replace("D", ""))
    holdout_opt_profit = best_dec["cum_profit_eur"]
    holdout_all_profit = deciles[-1]["cum_profit_eur"]

    roi_summary = {
        "holdout_rows": int(len(eval_df)),
        "holdout_conversions": total_conv,
        "holdout_base_conv_pct": round(base_rate * 100.0, 2),
        "d1_lift": deciles[0]["lift"],
        "d1_conv_pct": deciles[0]["conv_rate_pct"],
        "top3_decile_capture_pct": deciles[2]["cum_conv_capture_pct"],
        "top5_decile_capture_pct": deciles[4]["cum_conv_capture_pct"],
        "opt_target_pct": opt_dec_num * 10,
        "opt_capture_pct": best_dec["cum_conv_capture_pct"],
        "holdout_opt_profit_eur": round(holdout_opt_profit, 2),
        "holdout_all_profit_eur": round(holdout_all_profit, 2),
        "holdout_profit_gain_eur": round(holdout_opt_profit - holdout_all_profit, 2),
        "opt_profit_eur": round(holdout_opt_profit * scale_factor, 0),
        "all_contact_profit_eur": round(holdout_all_profit * scale_factor, 0),
        "scaled_profit_gain_eur": round((holdout_opt_profit - holdout_all_profit) * scale_factor, 0),
        "scale_factor": round(scale_factor, 4),
    }
    return deciles, roi_summary


def update_sqlite_database(results: Dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Build or refresh all 5 star-schema tables in `data/banking_marketing_roi.db`."""
    df_ord: pd.DataFrame = results["df_ordered"]
    df_feat: pd.DataFrame = results["df_feat"]

    dim_prospects = pd.DataFrame(
        {
            "contact_id": df_ord["contact_id"].astype(int),
            "age": df_ord["age"].astype(int),
            "age_band": df_feat["age_band"].astype(str),
            "job": df_ord["job"].astype(str),
            "marital": df_ord["marital"].astype(str),
            "education": df_ord["education"].astype(str),
            "default": df_ord["default"].astype(str),
            "housing": df_ord["housing"].astype(str),
            "loan": df_ord["loan"].astype(str),
        }
    )

    fact_campaign_contacts = pd.DataFrame(
        {
            "contact_id": df_ord["contact_id"].astype(int),
            "contact": df_ord["contact"].astype(str),
            "month": df_ord["month"].astype(str),
            "day_of_week": df_ord["day_of_week"].astype(str),
            "campaign": df_ord["campaign"].astype(int),
            "pdays": df_ord["pdays"].astype(int),
            "previous": df_ord["previous"].astype(int),
            "poutcome": df_ord["poutcome"].astype(str),
            "was_prev_contacted": df_feat["was_prev_contacted"].astype(int),
            "duration": df_ord["duration"].astype(int),
            "converted": df_feat["converted"].astype(int),
            "split": df_ord["split"].astype(str),
        }
    )

    dim_macro_economy = pd.DataFrame(
        {
            "contact_id": df_ord["contact_id"].astype(int),
            "emp_var_rate": df_ord["emp.var.rate"].astype(float),
            "cons_price_idx": df_ord["cons.price.idx"].astype(float),
            "cons_conf_idx": df_ord["cons.conf.idx"].astype(float),
            "euribor3m": df_ord["euribor3m"].astype(float),
            "nr_employed": df_ord["nr.employed"].astype(float),
            "euribor_regime": df_feat["euribor_regime"].astype(str),
        }
    )

    fact_propensity_scores = pd.DataFrame(
        {
            "contact_id": df_ord["contact_id"].astype(int),
            "split": df_ord["split"].astype(str),
            "converted": df_feat["converted"].astype(int),
            "pred_propensity": results["full_probs"],
            "target_tier": results["target_tiers"],
        }
    )

    ref_model_benchmarks = pd.DataFrame(results["benchmarks"])

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        dim_prospects.to_sql("dim_prospects", con, if_exists="replace", index=False)
        fact_campaign_contacts.to_sql("fact_campaign_contacts", con, if_exists="replace", index=False)
        dim_macro_economy.to_sql("dim_macro_economy", con, if_exists="replace", index=False)
        fact_propensity_scores.to_sql("fact_propensity_scores", con, if_exists="replace", index=False)
        ref_model_benchmarks.to_sql("ref_model_benchmarks", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_contacts_id ON fact_campaign_contacts(contact_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_macro_id ON dim_macro_economy(contact_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_prop_id ON fact_propensity_scores(contact_id)")


def export_sql_queries(
    db_path: Path = DB_PATH,
    sql_dir: Path = SQL_DIR,
    out_dir: Path = SQL_RESULTS_DIR,
) -> Dict[str, List[Dict[str, Any]]]:
    """Execute all 5 SQL scripts against SQLite and export CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, List[Dict[str, Any]]] = {}
    with sqlite3.connect(db_path) as con:
        for sql_file in sorted(sql_dir.glob("*.sql")):
            query = sql_file.read_text(encoding="utf-8")
            df_res = pd.read_sql_query(query, con)
            csv_path = out_dir / f"{sql_file.stem}.csv"
            df_res.to_csv(csv_path, index=False)
            outputs[sql_file.stem] = df_res.to_dict(orient="records")
    return outputs


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def run_pipeline() -> Dict[str, Any]:
    """Execute full chronological pipeline, refresh SQLite + SQL CSVs, and write manifest."""
    df_raw = pd.read_parquet(PARQUET_PATH)
    results = train_and_evaluate_models(df_raw)
    update_sqlite_database(results, DB_PATH)
    sql_outputs = export_sql_queries(DB_PATH, SQL_DIR, SQL_RESULTS_DIR)

    df_ord = results["df_ordered"]
    roi = results["roi_summary"]

    manifest = {
        "dataset": "UCI Bank Marketing Full Additional (41,188 retail bank outreach records, May 2008 - Nov 2010)",
        "url": UCI_BANK_URL,
        "validation_design": "Chronological 80/20 out-of-time split (train n=32,950 May 2008-May 2009; holdout test n=8,238 May 2009-Nov 2010)",
        "n_rows": int(len(df_ord)),
        "n_train": int((df_ord["split"] == "train").sum()),
        "n_test": int((df_ord["split"] == "test").sum()),
        "n_conversions": int(df_ord["converted"].sum()),
        "base_conv_pct": round(float(df_ord["converted"].mean() * 100.0), 2),
        "train_conv_pct": round(float(df_ord.loc[df_ord["split"] == "train", "converted"].mean() * 100.0), 2),
        "test_conv_pct": roi["holdout_base_conv_pct"],
        "cellular_conv_pct": round(
            float(df_ord.loc[df_ord["contact"] == "cellular", "converted"].mean() * 100.0), 2
        ),
        "telephone_conv_pct": round(
            float(df_ord.loc[df_ord["contact"] == "telephone", "converted"].mean() * 100.0), 2
        ),
        "prev_success_conv_pct": round(
            float(df_ord.loc[df_ord["poutcome"] == "success", "converted"].mean() * 100.0), 2
        ),
        "low_euribor_conv_pct": round(
            float(df_ord.loc[df_ord["euribor3m"] < 1.5, "converted"].mean() * 100.0), 2
        ),
        "mid_euribor_transitional_n": int(((df_ord["euribor3m"] >= 1.5) & (df_ord["euribor3m"] <= 4.0)).sum()),
        "mid_euribor_conv_pct": round(
            float(
                df_ord.loc[
                    (df_ord["euribor3m"] >= 1.5) & (df_ord["euribor3m"] <= 4.0), "converted"
                ].mean()
                * 100.0
            ),
            2,
        ),
        "high_euribor_conv_pct": round(
            float(df_ord.loc[df_ord["euribor3m"] > 4.0, "converted"].mean() * 100.0), 2
        ),
        "best_model": results["best_model"],
        "best_auc_clean": results["best_auc_clean"],
        "best_ap_clean": results["best_ap_clean"],
        "max_auc_clean": results["max_auc_clean"],
        "leaky_auc_with_duration": results["leaky_auc_with_duration"],
        "random_split_macro_leaky_auc": results["random_split_macro_leaky_auc"],
        "d1_lift": roi["d1_lift"],
        "d1_conv_pct": roi["d1_conv_pct"],
        "top3_decile_capture_pct": roi["top3_decile_capture_pct"],
        "top5_decile_capture_pct": roi["top5_decile_capture_pct"],
        "opt_target_pct": roi["opt_target_pct"],
        "opt_capture_pct": roi["opt_capture_pct"],
        "call_cost_eur": CALL_COST_EUR,
        "deposit_margin_eur": DEPOSIT_MARGIN_EUR,
        "holdout_opt_profit_eur": roi["holdout_opt_profit_eur"],
        "holdout_all_profit_eur": roi["holdout_all_profit_eur"],
        "holdout_profit_gain_eur": roi["holdout_profit_gain_eur"],
        "opt_profit_eur": roi["opt_profit_eur"],
        "all_contact_profit_eur": roi["all_contact_profit_eur"],
        "scaled_profit_gain_eur": roi["scaled_profit_gain_eur"],
        "benchmarks": results["benchmarks"],
        "perm_importance_top": results["perm_importance_top"],
        "shap_top": results["shap_top"],
        "fatigue": sql_outputs["01_campaign_touchpoint_fatigue"],
        "retargeting": sql_outputs["02_channel_and_retargeting_lift"],
        "macro": sql_outputs["03_macro_euribor_rate_elasticity"],
        "monthly": sql_outputs["04_monthly_seasonal_conversion_funnel"],
        "segments": sql_outputs["05_customer_segment_job_age_yield"],
        "deciles": results["deciles"],
    }

    clean_manifest = _sanitize_for_json(manifest)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(clean_manifest, indent=2, allow_nan=False), encoding="utf-8")
    return clean_manifest


if __name__ == "__main__":
    summary = run_pipeline()
    print(
        f"[Banking Pipeline] Chronological 80/20 complete | "
        f"Best={summary['best_model']} (AUC={summary['best_auc_clean']:.4f}, AP={summary['best_ap_clean']:.4f}) | "
        f"Optimal cutoff=Top {summary['opt_target_pct']}% | "
        f"Holdout profit=EUR {summary['holdout_opt_profit_eur']:,.0f} vs blanket EUR {summary['holdout_all_profit_eur']:,.0f}"
    )
