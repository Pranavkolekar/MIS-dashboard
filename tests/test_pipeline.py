"""End-to-end verification tests for cleaning, ML models, inference, and dashboard helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from config import (
    ASPECT_KEYS,
    CLEANED_ASPECT_CSV_PATH,
    CLEANED_STUDENT_CSV_PATH,
    CLEANING_REPORT_PATH,
    MODEL_EVAL_DIR,
    OUTPUTS_DIR,
    RAW_CSV_PATH,
    SAVED_MODELS_DIR,
)
from data_cleaning import clean_display_text, clean_ml_text, run_cleaning_pipeline
from ml.predict import load_saved_models, predict_feedback, score_unlabeled_records
from utils.page_helpers import compute_aspect_stats_table


def test_raw_and_cleaned_files_exist() -> None:
    assert RAW_CSV_PATH.exists(), "Raw CSV snapshot must exist"
    assert CLEANED_STUDENT_CSV_PATH.exists(), "Cleaned student CSV must exist"
    assert CLEANED_ASPECT_CSV_PATH.exists(), "Cleaned aspect CSV must exist"
    assert CLEANING_REPORT_PATH.exists(), "Cleaning summary JSON must exist"


def test_cleaning_pipeline_integrity() -> None:
    students_df, aspects_df, report = run_cleaning_pipeline(save_outputs=False)
    assert report["raw_student_rows"] == 185
    assert report["normalized_duplicate_rows_removed"] == 14
    assert len(students_df) == 171
    assert len(aspects_df) == 171 * 6

    valid_labels = aspects_df["sentiment_label"].dropna().astype(int).unique()
    assert set(valid_labels).issubset({-1, 0, 1})
    assert int(aspects_df["has_missing_label"].sum()) == 5
    assert int(aspects_df["is_label_anomaly_suspect"].sum()) == 4


def test_text_cleaning_preserves_negations_and_cleans_formatting() -> None:
    assert clean_display_text("GOOD\n\nWORK   HERE") == "Good work here"
    ml_out = clean_ml_text("Teachers don't interact & books aren't availabe")
    assert "do not" in ml_out
    assert "are not" in ml_out
    assert "available" in ml_out


def test_eda_outputs_exist() -> None:
    eda_json = OUTPUTS_DIR / "eda_summary.json"
    assert eda_json.exists()
    with open(eda_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["dataset_scope"]["cleaned_student_rows"] == 171
    charts = list((OUTPUTS_DIR / "charts").glob("*.png"))
    assert len(charts) >= 6


def test_saved_models_and_evaluation_artifacts() -> None:
    assert (SAVED_MODELS_DIR / "sentiment_model.joblib").exists()
    assert (SAVED_MODELS_DIR / "category_model.joblib").exists()
    assert (MODEL_EVAL_DIR / "model_metrics_report.json").exists()

    bundle = load_saved_models(SAVED_MODELS_DIR)
    assert "sentiment_model" in bundle
    assert "category_model" in bundle

    # Sentiment + Category inference checks
    pos_res = predict_feedback("Teachers are very punctual and explain every concept clearly.", bundle=bundle)
    assert pos_res["valid"] is True
    assert pos_res["sentiment_label"] == "Positive"
    assert pos_res["aspect_key"] in ASPECT_KEYS

    neg_lab = predict_feedback(
        "Lab instruments and computers are not working properly and practical evaluation is too strict.",
        bundle=bundle,
    )
    assert neg_lab["valid"] is True
    assert neg_lab["sentiment_label"] == "Negative"
    assert neg_lab["aspect_key"] == "labwork"

    # Empty / whitespace error handling
    empty_res = predict_feedback("   ", bundle=bundle)
    assert empty_res["valid"] is False
    assert "error" in empty_res

    # Generic short flag
    short_res = predict_feedback("good", bundle=bundle)
    assert short_res["valid"] is True
    assert short_res["is_generic_short"] is True


def test_unlabeled_scoring_and_aspect_stats() -> None:
    aspects_df = pd.read_csv(CLEANED_ASPECT_CSV_PATH)
    bundle = load_saved_models(SAVED_MODELS_DIR)

    scored = score_unlabeled_records(aspects_df, bundle=bundle)
    assert len(scored) == 5
    assert set(scored["predicted_sentiment_name"]).issubset({"Positive", "Neutral", "Negative"})

    stats = compute_aspect_stats_table(aspects_df)
    assert len(stats) == 6
    assert (stats["satisfaction_pct"] >= 0).all() and (stats["satisfaction_pct"] <= 100).all()


def test_dashboard_files_compile_cleanly() -> None:
    root = Path(__file__).resolve().parent.parent
    py_files = [root / "app.py"] + sorted((root / "pages").glob("*.py"))
    assert len(py_files) == 8
    for p in py_files:
        source = p.read_text(encoding="utf-8")
        compile(source, str(p), "exec")
