"""Shared NLP preprocessing and leakage-safe dataset preparation for ML."""

from __future__ import annotations

import pandas as pd

from data_cleaning import GENERIC_SHORT_COMMENTS, clean_ml_text


def preprocess_input_text(text: str) -> str:
    """Apply the exact same text normalization used during model training."""
    return clean_ml_text(text)


def is_generic_short_text(ml_text: str) -> bool:
    """Return True if normalized text is a low-information generic reply (e.g. 'good')."""
    return ml_text.strip() in GENERIC_SHORT_COMMENTS


def prepare_sentiment_dataset(
    aspect_df: pd.DataFrame,
    exclude_anomalies: bool = False,
    deduplicate_text_label: bool = False,
) -> pd.DataFrame:
    """Filter aspect records to valid labeled rows for sentiment classification."""
    df = aspect_df[aspect_df["sentiment_label"].notna()].copy()
    df["sentiment_label"] = df["sentiment_label"].astype(int)
    df["ml_text"] = df["ml_text"].fillna("").astype(str).str.strip()
    df = df[df["ml_text"] != ""].copy()

    if exclude_anomalies and "is_label_anomaly_suspect" in df.columns:
        df = df[~df["is_label_anomaly_suspect"]].copy()

    if deduplicate_text_label:
        df = df.drop_duplicates(subset=["ml_text", "sentiment_label"], keep="first").copy()

    return df.reset_index(drop=True)


def prepare_category_dataset(
    aspect_df: pd.DataFrame,
    substantive_only: bool = True,
) -> pd.DataFrame:
    """Prepare records for 6-class aspect/feedback category classification.

    Generic single-word answers such as 'good' or 'average' contain zero topical
    information across aspects, so substantive_only=True focuses training and
    evaluation on descriptive student comments.
    """
    df = aspect_df.copy()
    df["ml_text"] = df["ml_text"].fillna("").astype(str).str.strip()
    df = df[df["ml_text"] != ""].copy()

    if substantive_only:
        df = df[(~df["is_generic_comment"]) & (df["word_count"] >= 3)].copy()

    return df.reset_index(drop=True)
