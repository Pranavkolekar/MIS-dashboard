"""Cached data and model loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    CLEANED_ASPECT_CSV_PATH,
    CLEANED_STUDENT_CSV_PATH,
    CLEANING_REPORT_PATH,
    MODEL_EVAL_DIR,
    OUTPUTS_DIR,
    RAW_CSV_PATH,
    SAVED_MODELS_DIR,
)
from ml.predict import load_saved_models


@st.cache_data(show_spinner=False)
def load_cleaned_student_data() -> pd.DataFrame:
    """Load deduplicated student-level dataset."""
    if not CLEANED_STUDENT_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned student CSV missing at {CLEANED_STUDENT_CSV_PATH}. Run `python data_cleaning.py`."
        )
    return pd.read_csv(CLEANED_STUDENT_CSV_PATH)


@st.cache_data(show_spinner=False)
def load_cleaned_aspect_data() -> pd.DataFrame:
    """Load aspect-level long-format dataset."""
    if not CLEANED_ASPECT_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned aspect CSV missing at {CLEANED_ASPECT_CSV_PATH}. Run `python data_cleaning.py`."
        )
    return pd.read_csv(CLEANED_ASPECT_CSV_PATH)


@st.cache_data(show_spinner=False)
def load_raw_student_data() -> pd.DataFrame:
    """Load raw CSV snapshot for data lineage comparisons."""
    if not RAW_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(RAW_CSV_PATH)


@st.cache_data(show_spinner=False)
def load_cleaning_summary() -> dict[str, Any]:
    """Load Phase 2 data-cleaning summary metadata."""
    if not CLEANING_REPORT_PATH.exists():
        return {}
    with open(CLEANING_REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_eda_summary() -> dict[str, Any]:
    """Load Phase 3 EDA metrics JSON."""
    eda_path = OUTPUTS_DIR / "eda_summary.json"
    if not eda_path.exists():
        return {}
    with open(eda_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_model_report() -> dict[str, Any]:
    """Load Phase 4 model evaluation report."""
    rep_path = MODEL_EVAL_DIR / "model_metrics_report.json"
    if not rep_path.exists():
        return {}
    with open(rep_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def get_ml_bundle() -> dict[str, Any]:
    """Load Joblib-saved ML pipelines once per server process."""
    return load_saved_models(SAVED_MODELS_DIR)
