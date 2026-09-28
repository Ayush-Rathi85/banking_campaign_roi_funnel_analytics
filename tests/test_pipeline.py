"""Acceptance & regression tests for banking campaign ROI funnel pipeline."""
import json
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import (
    CAT_FEATURES,
    NUM_FEATURES,
    assign_chronological_split,
    compute_decile_lift_and_roi,
    prepare_precall_features,
)


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {constant}")


def test_chronological_split_ordering():
    df = pd.DataFrame({"contact_id": np.arange(100, 0, -1), "val": np.arange(100)})
    out = assign_chronological_split(df, train_frac=0.80)
    train_ids = out.loc[out["split"] == "train", "contact_id"]
    test_ids = out.loc[out["split"] == "test", "contact_id"]
    assert len(train_ids) == 80
    assert len(test_ids) == 20
    assert train_ids.max() < test_ids.min()


def test_prepare_precall_features_excludes_duration():
    assert "duration" not in (CAT_FEATURES + NUM_FEATURES)
    sample = pd.DataFrame(
        [
            {
                "contact_id": 1,
                "age": 35,
                "job": "technician",
                "marital": "married",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "mon",
                "duration": 999,
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": 1.1,
                "cons.price.idx": 93.994,
                "cons.conf.idx": -36.4,
                "euribor3m": 4.857,
                "nr.employed": 5191.0,
                "y": "no",
            }
        ]
    )
    feat = prepare_precall_features(sample)
    assert "duration" not in feat.columns
    for col in ("was_prev_contacted", "pdays_clean", "prev_success", "is_cellular", "is_first_call", "over_3_calls", "converted"):
        assert col in feat.columns
    assert int(feat["was_prev_contacted"].iloc[0]) == 0
    assert float(feat["pdays_clean"].iloc[0]) == 30.0
    assert int(feat["converted"].iloc[0]) == 0


def test_compute_decile_lift_and_roi():
    rng = np.random.default_rng(42)
    n = 200
    y_prob = np.linspace(0.95, 0.05, n)
    y_true = (rng.random(n) < y_prob * 0.45).astype(int)
    if y_true.sum() == 0:
        y_true[0] = 1
    attempts = np.full(n, 2, dtype=int)

    deciles, roi = compute_decile_lift_and_roi(y_true, y_prob, attempts, total_portfolio_rows=1000)
    assert len(deciles) == 10
    assert deciles[0]["decile"] == "D1"
    assert deciles[-1]["decile"] == "D10"
    assert deciles[0]["lift"] >= 1.0
    assert deciles[-1]["cum_conv_capture_pct"] == 100.0
    assert roi["scale_factor"] == 5.0
    assert roi["holdout_opt_profit_eur"] >= roi["holdout_all_profit_eur"]


def test_sqlite_five_tables_split_and_sql_scripts():
    db_path = ROOT / "data" / "banking_marketing_roi.db"
    assert db_path.exists(), f"Missing database: {db_path}"

    expected_tables = {
        "dim_prospects",
        "fact_campaign_contacts",
        "dim_macro_economy",
        "fact_propensity_scores",
        "ref_model_benchmarks",
    }
    with sqlite3.connect(db_path) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert expected_tables.issubset(tables)
        assert len(tables) == 5

        for tbl in ("fact_campaign_contacts", "fact_propensity_scores"):
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({tbl})").fetchall()}
            assert "split" in cols, f"Missing 'split' column in {tbl}"
            split_counts = dict(con.execute(f"SELECT split, COUNT(*) FROM {tbl} GROUP BY split").fetchall())
            assert split_counts == {"train": 32950, "test": 8238}

        sql_files = sorted((ROOT / "sql").glob("*.sql"))
        assert len(sql_files) == 5
        for sql_file in sql_files:
            df_res = pd.read_sql_query(sql_file.read_text(encoding="utf-8"), con)
            assert len(df_res) > 0, f"SQL query returned 0 rows: {sql_file.name}"


def test_metrics_manifest_strict_json():
    manifest_path = ROOT / "outputs" / "metrics_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    assert manifest["n_rows"] == 41188
    assert manifest["n_train"] == 32950
    assert manifest["n_test"] == 8238
    assert manifest["leaky_auc_with_duration"] > manifest["best_auc_clean"]
    assert len(manifest["deciles"]) == 10
    assert len(manifest["benchmarks"]) == 4
