"""Model evaluation utilities and warm-themed evaluation visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import MODEL_EVAL_DIR, THEME


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    labels: list[Any],
    target_names: list[str],
) -> dict[str, Any]:
    """Compute comprehensive multi-class metrics and confusion matrix."""
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1_score": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in target_names
        },
        "confusion_matrix": cm.tolist(),
        "labels": [str(x) for x in target_names],
    }


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Save a warm-themed confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    fig.patch.set_facecolor(THEME["background"])
    ax.set_facecolor(THEME["card"])

    cmap = sns.light_palette(THEME["primary"], as_cmap=True)
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.8,
        linecolor=THEME["border"],
        cbar=False,
        ax=ax,
    )
    wrapped_title = title.replace(" (", "\n(")
    ax.set_title(wrapped_title, color=THEME["dark_text"], fontweight="bold", pad=12, fontsize=11.5)
    ax.set_xlabel("Predicted Label", color=THEME["dark_text"])
    ax.set_ylabel("True Label", color=THEME["dark_text"])
    ax.tick_params(colors=THEME["dark_text"])
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def save_model_comparison_plot(
    comparison_rows: list[dict[str, Any]],
    title: str,
    output_path: Path,
) -> None:
    """Save grouped CV vs Held-out Macro F1 and Accuracy bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(comparison_rows).sort_values("cv_macro_f1", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    fig.patch.set_facecolor(THEME["background"])
    ax.set_facecolor(THEME["card"])

    y = np.arange(len(df))
    h = 0.34
    ax.barh(y - h / 2, df["cv_macro_f1"], height=h, color=THEME["primary"], label="5-Fold Grouped CV Macro F1")
    ax.barh(y + h / 2, df["cv_accuracy"], height=h, color=THEME["success"], label="5-Fold Grouped CV Accuracy")

    for idx, (_, r) in enumerate(df.iterrows()):
        ax.text(r["cv_macro_f1"] + 0.01, idx - h / 2, f"{r['cv_macro_f1']:.3f}", va="center", fontsize=9, color=THEME["dark_text"])
        ax.text(r["cv_accuracy"] + 0.01, idx + h / 2, f"{r['cv_accuracy']:.3f}", va="center", fontsize=9, color=THEME["dark_text"])

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_name"], color=THEME["dark_text"])
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Score", color=THEME["dark_text"])
    wrapped_title = title.replace(" (", "\n(")
    ax.set_title(wrapped_title, color=THEME["dark_text"], fontweight="bold", pad=28, fontsize=11.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        facecolor=THEME["card"],
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)
