"""Phase 4: Train, evaluate, compare, and persist ML models using Joblib.

Trains two leakage-safe NLP pipelines on the cleaned dataset:
  1. Aspect Sentiment Classifier (3-class: Negative -1, Neutral 0, Positive +1)
  2. Feedback Category Classifier (6-class: Teaching, Course Content, Examination,
     Lab Work, Library Facilities, Extracurricular) on substantive comments

Also performs leave-one-aspect-out driver analysis and exports evaluation plots
and structured reports into `outputs/model_evaluation/` and `ml/saved_models/`.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from config import (
    ASPECT_KEYS,
    ASPECT_LABELS,
    CLEANED_ASPECT_CSV_PATH,
    CLEANED_STUDENT_CSV_PATH,
    MODEL_EVAL_DIR,
    RANDOM_STATE,
    SAVED_MODELS_DIR,
    SENTIMENT_MAP,
)
from ml.evaluation import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_model_comparison_plot,
)
from ml.preprocessing import prepare_category_dataset, prepare_sentiment_dataset


def build_tfidf_union(min_df: int = 2) -> FeatureUnion:
    """Create combined word + subword character n-gram TF-IDF vectorizer."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=4500,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[a-z0-9_]{2,}\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=min_df,
                    max_features=5500,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _build_logistic_regression() -> LogisticRegression:
    """Instantiate LogisticRegression cleanly across scikit-learn versions."""
    params = inspect.signature(LogisticRegression).parameters
    kwargs: dict[str, Any] = {
        "class_weight": "balanced",
        "max_iter": 2000,
        "random_state": RANDOM_STATE,
    }
    if "alpha" in params:
        kwargs["alpha"] = round(1.0 / 1.5, 6)
    else:
        kwargs["C"] = 1.5
    return LogisticRegression(**kwargs)


def get_candidate_models() -> dict[str, Any]:
    """Return candidate classifiers selected for sparse imbalanced text data."""
    return {
        "Logistic Regression (Balanced)": _build_logistic_regression(),
        "Calibrated LinearSVC (Balanced)": CalibratedClassifierCV(
            estimator=LinearSVC(C=0.8, class_weight="balanced", random_state=RANDOM_STATE),
            cv=3,
            method="sigmoid",
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=250,
            max_depth=35,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_grouped_task(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
    group_col: str,
    label_order: list[Any],
    target_names: list[str],
    min_df: int = 2,
) -> dict[str, Any]:
    """Compare candidate pipelines using 5-fold StratifiedGroupKFold + held-out fold."""
    X = np.asarray(df[text_col].astype(str).tolist(), dtype=object)
    y = np.asarray(df[target_col].tolist())
    groups = np.asarray(df[group_col].astype(str).tolist(), dtype=object)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X, y, groups))
    train_idx_holdout, test_idx_holdout = splits[0]

    candidates = get_candidate_models()
    comparison_rows: list[dict[str, Any]] = []
    heldout_details: dict[str, dict[str, Any]] = {}

    for model_name, clf in candidates.items():
        # 5-fold out-of-fold predictions across all folds (student-grouped!)
        oof_preds = np.empty_like(y)
        for tr_i, te_i in splits:
            pipe = Pipeline([("features", build_tfidf_union(min_df=min_df)), ("clf", clf)])
            pipe.fit(X[tr_i], y[tr_i])
            oof_preds[te_i] = pipe.predict(X[te_i])

        cv_metrics = compute_classification_metrics(y, oof_preds, label_order, target_names)

        # Explicit 80/20 grouped holdout split metrics
        holdout_pipe = Pipeline([("features", build_tfidf_union(min_df=min_df)), ("clf", clf)])
        holdout_pipe.fit(X[train_idx_holdout], y[train_idx_holdout])
        holdout_preds = holdout_pipe.predict(X[test_idx_holdout])
        holdout_metrics = compute_classification_metrics(
            y[test_idx_holdout], holdout_preds, label_order, target_names
        )

        comparison_rows.append(
            {
                "model_name": model_name,
                "cv_accuracy": cv_metrics["accuracy"],
                "cv_macro_precision": cv_metrics["macro_precision"],
                "cv_macro_recall": cv_metrics["macro_recall"],
                "cv_macro_f1": cv_metrics["macro_f1"],
                "cv_weighted_f1": cv_metrics["weighted_f1"],
                "holdout_accuracy": holdout_metrics["accuracy"],
                "holdout_macro_f1": holdout_metrics["macro_f1"],
            }
        )
        heldout_details[model_name] = {
            "cv_oof_metrics": cv_metrics,
            "holdout_metrics": holdout_metrics,
        }

    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_macro_f1", ascending=False)
    best_model_name = str(comparison_df.iloc[0]["model_name"])
    best_clf = get_candidate_models()[best_model_name]
    final_pipeline = Pipeline([("features", build_tfidf_union(min_df=min_df)), ("clf", best_clf)])
    final_pipeline.fit(X, y)

    return {
        "best_model_name": best_model_name,
        "final_pipeline": final_pipeline,
        "comparison": comparison_df.to_dict(orient="records"),
        "best_cv_metrics": heldout_details[best_model_name]["cv_oof_metrics"],
        "best_holdout_metrics": heldout_details[best_model_name]["holdout_metrics"],
        "all_model_details": heldout_details,
        "sample_count": int(len(df)),
        "unique_groups": int(df[group_col].nunique()),
        "holdout_train_size": int(len(train_idx_holdout)),
        "holdout_test_size": int(len(test_idx_holdout)),
    }


def extract_top_informative_terms(
    pipeline: Pipeline,
    class_labels: list[str],
    top_n: int = 12,
) -> dict[str, list[dict[str, float]]]:
    """Extract top positive word n-gram coefficients if classifier is LogisticRegression."""
    clf = pipeline.named_steps["clf"]
    features: FeatureUnion = pipeline.named_steps["features"]
    word_vec: TfidfVectorizer = dict(features.transformer_list)["word_tfidf"]
    word_names = word_vec.get_feature_names_out()
    n_word = len(word_names)

    if not hasattr(clf, "coef_"):
        return {}

    coefs = clf.coef_
    out: dict[str, list[dict[str, float]]] = {}
    for i, cname in enumerate(class_labels):
        row = coefs[i][:n_word]
        top_idx = np.argsort(row)[::-1][:top_n]
        out[cname] = [
            {"term": str(word_names[j]), "weight": round(float(row[j]), 4)}
            for j in top_idx
            if row[j] > 0
        ]
    return out


def compute_driver_analysis(students_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute leave-one-aspect-out correlation between each aspect and rest-of-experience."""
    rows = []
    label_cols = {k: f"{k}_label" for k in ASPECT_KEYS}
    for target_key in ASPECT_KEYS:
        other_cols = [label_cols[k] for k in ASPECT_KEYS if k != target_key]
        rest_mean = students_df[other_cols].mean(axis=1)
        target_series = students_df[label_cols[target_key]]
        valid_mask = target_series.notna() & rest_mean.notna()
        corr_with_rest = float(target_series[valid_mask].corr(rest_mean[valid_mask]))
        neg_rate = float((target_series.dropna() == -1).mean() * 100)
        mean_pol = float(target_series.dropna().mean())
        rows.append(
            {
                "aspect_key": target_key,
                "aspect_label": ASPECT_LABELS[target_key],
                "mean_polarity": round(mean_pol, 4),
                "negative_rate_pct": round(neg_rate, 2),
                "corr_with_other_aspects_mean": round(corr_with_rest, 4),
            }
        )
    return sorted(rows, key=lambda r: r["corr_with_other_aspects_mean"], reverse=True)


def run_training_pipeline() -> dict[str, Any]:
    """Train all models, run leakage-safe audits, save Joblib artifacts & evaluation charts."""
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    aspects_df = pd.read_csv(CLEANED_ASPECT_CSV_PATH)
    students_df = pd.read_csv(CLEANED_STUDENT_CSV_PATH)

    # 1. Sentiment Classification (3-class: -1, 0, 1)
    sent_df = prepare_sentiment_dataset(aspects_df, exclude_anomalies=False, deduplicate_text_label=False)
    sent_labels = [-1, 0, 1]
    sent_names = [SENTIMENT_MAP[k] for k in sent_labels]
    sent_res = evaluate_grouped_task(
        sent_df,
        text_col="ml_text",
        target_col="sentiment_label",
        group_col="student_id",
        label_order=sent_labels,
        target_names=sent_names,
        min_df=2,
    )

    # Unique-phrasing deduplicated audit (proves generalization beyond repeated short replies)
    sent_dedup_df = prepare_sentiment_dataset(aspects_df, exclude_anomalies=True, deduplicate_text_label=True)
    sent_dedup_res = evaluate_grouped_task(
        sent_dedup_df,
        text_col="ml_text",
        target_col="sentiment_label",
        group_col="student_id",
        label_order=sent_labels,
        target_names=sent_names,
        min_df=2,
    )

    # Save sentiment model & charts
    joblib.dump(sent_res["final_pipeline"], SAVED_MODELS_DIR / "sentiment_model.joblib")
    save_model_comparison_plot(
        sent_res["comparison"],
        "Sentiment Classifier Comparison (5-Fold Student-Grouped CV)",
        MODEL_EVAL_DIR / "sentiment_model_comparison.png",
    )
    save_confusion_matrix_plot(
        sent_res["best_cv_metrics"]["confusion_matrix"],
        sent_names,
        f"Sentiment Out-of-Fold Confusion Matrix ({sent_res['best_model_name']})",
        MODEL_EVAL_DIR / "sentiment_confusion_matrix.png",
    )

    # 2. Category / Aspect Classification (6-class on substantive comments >= 3 words)
    cat_df = prepare_category_dataset(aspects_df, substantive_only=True)
    cat_labels = list(ASPECT_KEYS)
    cat_names = [ASPECT_LABELS[k] for k in cat_labels]
    cat_res = evaluate_grouped_task(
        cat_df,
        text_col="ml_text",
        target_col="aspect_key",
        group_col="student_id",
        label_order=cat_labels,
        target_names=cat_names,
        min_df=2,
    )

    joblib.dump(cat_res["final_pipeline"], SAVED_MODELS_DIR / "category_model.joblib")
    save_model_comparison_plot(
        cat_res["comparison"],
        "Feedback Category Classifier Comparison (Substantive Comments, 5-Fold Grouped CV)",
        MODEL_EVAL_DIR / "category_model_comparison.png",
    )
    save_confusion_matrix_plot(
        cat_res["best_cv_metrics"]["confusion_matrix"],
        cat_names,
        f"Feedback Category Confusion Matrix ({cat_res['best_model_name']})",
        MODEL_EVAL_DIR / "category_confusion_matrix.png",
    )

    # 3. Extract interpretable keywords & driver analysis
    sent_top_terms = {}
    if isinstance(sent_res["final_pipeline"].named_steps["clf"], LogisticRegression):
        sent_top_terms = extract_top_informative_terms(sent_res["final_pipeline"], sent_names, top_n=12)
    else:
        # Also fit a reference LR to surface interpretable n-gram signals transparently
        ref_lr = Pipeline(
            [
                ("features", build_tfidf_union(min_df=2)),
                ("clf", _build_logistic_regression()),
            ]
        )
        ref_lr.fit(
            np.asarray(sent_df["ml_text"].astype(str).tolist(), dtype=object),
            np.asarray(sent_df["sentiment_label"].tolist()),
        )
        sent_top_terms = extract_top_informative_terms(ref_lr, sent_names, top_n=12)

    driver_rows = compute_driver_analysis(students_df)

    report = {
        "sentiment_task": {
            "description": "3-class aspect sentiment classification (Negative -1, Neutral 0, Positive +1) using Word+Char TF-IDF.",
            "validation_strategy": "5-fold StratifiedGroupKFold grouped by student_id + 80/20 student-grouped holdout split.",
            "sample_count": sent_res["sample_count"],
            "unique_students": sent_res["unique_groups"],
            "best_model_name": sent_res["best_model_name"],
            "comparison": sent_res["comparison"],
            "best_cv_metrics": sent_res["best_cv_metrics"],
            "best_holdout_metrics": sent_res["best_holdout_metrics"],
            "unique_phrasing_audit": {
                "description": "Deduplicated (ml_text, label) with 4 suspected label anomalies excluded to measure generalization on unseen unique phrasings.",
                "sample_count": sent_dedup_res["sample_count"],
                "best_model_name": sent_dedup_res["best_model_name"],
                "cv_metrics": sent_dedup_res["best_cv_metrics"],
            },
            "top_informative_terms": sent_top_terms,
        },
        "category_task": {
            "description": "6-class feedback category routing (Teaching, Course Content, Examination, Lab Work, Library, Extracurricular).",
            "limitation_note": "Trained and evaluated on substantive comments (>=3 words, non-generic) because generic 1-word answers like 'good' have no topic signal.",
            "sample_count": cat_res["sample_count"],
            "unique_students": cat_res["unique_groups"],
            "best_model_name": cat_res["best_model_name"],
            "comparison": cat_res["comparison"],
            "best_cv_metrics": cat_res["best_cv_metrics"],
            "best_holdout_metrics": cat_res["best_holdout_metrics"],
        },
        "driver_analysis": driver_rows,
    }

    with open(SAVED_MODELS_DIR / "model_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(MODEL_EVAL_DIR / "model_metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_training_pipeline()
    print("=== PHASE 4: MODEL TRAINING & EVALUATION COMPLETE ===")
    s = rep["sentiment_task"]
    print(f"\n[Sentiment] Best: {s['best_model_name']} (n={s['sample_count']})")
    print(f"  5-Fold Grouped CV -> Acc={s['best_cv_metrics']['accuracy']:.4f}, MacroF1={s['best_cv_metrics']['macro_f1']:.4f}, WeightedF1={s['best_cv_metrics']['weighted_f1']:.4f}")
    print(f"  Holdout Split     -> Acc={s['best_holdout_metrics']['accuracy']:.4f}, MacroF1={s['best_holdout_metrics']['macro_f1']:.4f}")
    u = s["unique_phrasing_audit"]
    print(f"  Unique-Text Audit -> n={u['sample_count']}, Best={u['best_model_name']}, Acc={u['cv_metrics']['accuracy']:.4f}, MacroF1={u['cv_metrics']['macro_f1']:.4f}")

    c = rep["category_task"]
    print(f"\n[Category] Best: {c['best_model_name']} (n={c['sample_count']})")
    print(f"  5-Fold Grouped CV -> Acc={c['best_cv_metrics']['accuracy']:.4f}, MacroF1={c['best_cv_metrics']['macro_f1']:.4f}")
    print(f"  Holdout Split     -> Acc={c['best_holdout_metrics']['accuracy']:.4f}, MacroF1={c['best_holdout_metrics']['macro_f1']:.4f}")
