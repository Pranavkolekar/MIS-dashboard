"""Saved model loading and unified prediction API for Streamlit and batch inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import ASPECT_LABELS, SAVED_MODELS_DIR, SENTIMENT_MAP
from data_cleaning import extract_themes
from ml.preprocessing import is_generic_short_text, preprocess_input_text


class ModelBundleNotFoundError(FileNotFoundError):
    """Raised when saved Joblib models have not been trained yet."""


def load_saved_models(models_dir: Path = SAVED_MODELS_DIR) -> dict[str, Any]:
    """Load pre-trained sentiment and category models along with evaluation metadata."""
    sent_path = models_dir / "sentiment_model.joblib"
    cat_path = models_dir / "category_model.joblib"
    report_path = models_dir / "model_report.json"

    if not sent_path.exists() or not cat_path.exists():
        raise ModelBundleNotFoundError(
            "Saved ML models not found. Run `python train_models.py` before launching inference."
        )

    sentiment_model = joblib.load(sent_path)
    category_model = joblib.load(cat_path)

    report: dict[str, Any] = {}
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    return {
        "sentiment_model": sentiment_model,
        "category_model": category_model,
        "report": report,
    }


def _extract_class_probabilities(model: Any, texts: list[str]) -> tuple[np.ndarray, list[Any]]:
    """Return probability matrix and ordered classes cleanly."""
    classes = list(model.classes_)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(texts)
    else:
        scores = model.decision_function(texts)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    return probs, classes


def predict_feedback(
    text: str,
    bundle: dict[str, Any] | None = None,
    aspect_override: str | None = None,
) -> dict[str, Any]:
    """Predict sentiment polarity and feedback aspect category for raw student text."""
    if bundle is None:
        bundle = load_saved_models()

    cleaned_ml = preprocess_input_text(text)
    if not cleaned_ml:
        return {
            "valid": False,
            "error": "Please enter a non-empty student feedback comment.",
            "cleaned_text": "",
        }

    is_generic = is_generic_short_text(cleaned_ml)

    # 1. Sentiment Prediction
    sent_model = bundle["sentiment_model"]
    sent_probs_arr, sent_classes = _extract_class_probabilities(sent_model, [cleaned_ml])
    sent_probs_row = sent_probs_arr[0]
    best_sent_idx = int(np.argmax(sent_probs_row))
    pred_sent_code = int(sent_classes[best_sent_idx])
    pred_sent_name = SENTIMENT_MAP.get(pred_sent_code, str(pred_sent_code))
    sent_confidence = float(sent_probs_row[best_sent_idx])

    sent_prob_dict = {
        SENTIMENT_MAP.get(int(cls), str(cls)): round(float(p), 4)
        for cls, p in zip(sent_classes, sent_probs_row)
    }

    # 2. Aspect / Category Prediction
    cat_model = bundle["category_model"]
    cat_probs_arr, cat_classes = _extract_class_probabilities(cat_model, [cleaned_ml])
    cat_probs_row = cat_probs_arr[0]
    best_cat_idx = int(np.argmax(cat_probs_row))
    pred_aspect_key = str(cat_classes[best_cat_idx])
    pred_aspect_label = ASPECT_LABELS.get(pred_aspect_key, pred_aspect_key)
    cat_confidence = float(cat_probs_row[best_cat_idx])

    cat_prob_dict = {
        ASPECT_LABELS.get(str(cls), str(cls)): round(float(p), 4)
        for cls, p in zip(cat_classes, cat_probs_row)
    }

    theme_aspect = aspect_override if aspect_override in ASPECT_LABELS else pred_aspect_key
    detected_themes = extract_themes(theme_aspect, cleaned_ml)

    return {
        "valid": True,
        "cleaned_text": cleaned_ml,
        "is_generic_short": is_generic,
        "sentiment_code": pred_sent_code,
        "sentiment_label": pred_sent_name,
        "sentiment_confidence": round(sent_confidence, 4),
        "sentiment_probabilities": sent_prob_dict,
        "aspect_key": pred_aspect_key,
        "aspect_label": pred_aspect_label,
        "aspect_confidence": round(cat_confidence, 4),
        "aspect_probabilities": cat_prob_dict,
        "detected_themes": detected_themes,
    }


def score_unlabeled_records(
    aspect_df: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Predict sentiment transparently for rows with missing ground-truth labels."""
    if bundle is None:
        bundle = load_saved_models()

    missing_df = aspect_df[aspect_df["sentiment_label"].isna()].copy()
    if missing_df.empty:
        return missing_df

    sent_model = bundle["sentiment_model"]
    texts = missing_df["ml_text"].fillna("").astype(str).tolist()
    valid_mask = [bool(t.strip()) for t in texts]
    if not any(valid_mask):
        return missing_df.iloc[0:0].copy()
    missing_df = missing_df.loc[valid_mask].copy()
    texts = [t for t in texts if t.strip()]
    probs, classes = _extract_class_probabilities(sent_model, texts)
    best_idx = np.argmax(probs, axis=1)
    pred_codes = [int(classes[i]) for i in best_idx]
    pred_names = [SENTIMENT_MAP[c] for c in pred_codes]
    confs = [round(float(probs[r, best_idx[r]]), 4) for r in range(len(texts))]

    missing_df["predicted_sentiment_code"] = pred_codes
    missing_df["predicted_sentiment_name"] = pred_names
    missing_df["prediction_confidence"] = confs
    return missing_df
