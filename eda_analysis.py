"""Phase 3: Comprehensive Exploratory Data Analysis (EDA) & Chart Generation.

Generates descriptive statistics (`outputs/eda_summary.json`) and static + interactive
visualizations in `outputs/charts/` using the warm beige and brown theme.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from config import (
    ASPECT_KEYS,
    ASPECT_LABELS,
    CLEANED_ASPECT_CSV_PATH,
    CLEANED_STUDENT_CSV_PATH,
    CLEANING_REPORT_PATH,
    EDA_CHARTS_DIR,
    OUTPUTS_DIR,
    SENTIMENT_ORDER,
    THEME,
)


def apply_matplotlib_theme() -> None:
    """Apply consistent warm beige/brown styling to Matplotlib & Seaborn."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": THEME["background"],
            "axes.facecolor": THEME["card"],
            "axes.edgecolor": THEME["border"],
            "axes.labelcolor": THEME["dark_text"],
            "text.color": THEME["dark_text"],
            "xtick.color": THEME["dark_text"],
            "ytick.color": THEME["dark_text"],
            "grid.color": "#EADFD0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
        }
    )


def style_plotly_fig(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """Apply consistent warm beige/brown styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=THEME["dark_text"], size=16)),
        paper_bgcolor=THEME["card"],
        plot_bgcolor=THEME["card"],
        font=dict(color=THEME["dark_text"], family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(
            bgcolor="rgba(255,253,248,0.85)",
            bordercolor=THEME["border"],
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="#EDE3D5", linecolor=THEME["border"])
    fig.update_yaxes(gridcolor="#EDE3D5", linecolor=THEME["border"])
    return fig


def extract_top_ngrams(
    texts: pd.Series,
    ngram_range: tuple[int, int] = (1, 2),
    top_n: int = 12,
    stop_words: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute top n-gram frequencies safely while preserving negation cues."""
    clean_series = texts.fillna("").astype(str).str.strip()
    clean_series = clean_series[clean_series != ""]
    if len(clean_series) < 2:
        return []
    if stop_words is None:
        stop_words = sorted(ENGLISH_STOP_WORDS - {"not", "no", "never", "nor", "less", "lack"})
    vec = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words,
        min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    )
    try:
        mat = vec.fit_transform(clean_series)
    except ValueError:
        return []
    counts = np.asarray(mat.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(counts)[::-1][:top_n]
    return [{"term": str(terms[i]), "count": int(counts[i])} for i in order]


def run_eda(save_charts: bool = True) -> dict[str, Any]:
    """Run full EDA on cleaned student and aspect datasets and export visualizations."""
    apply_matplotlib_theme()
    EDA_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    students_df = pd.read_csv(CLEANED_STUDENT_CSV_PATH)
    aspects_df = pd.read_csv(CLEANED_ASPECT_CSV_PATH)
    with open(CLEANING_REPORT_PATH, "r", encoding="utf-8") as f:
        cleaning_report = json.load(f)

    valid_aspects = aspects_df[aspects_df["sentiment_label"].notna()].copy()
    valid_aspects["sentiment_label"] = valid_aspects["sentiment_label"].astype(int)

    # 1. Overall & Aspect Metrics
    sentiment_counts = valid_aspects["sentiment_name"].value_counts().to_dict()
    total_valid = len(valid_aspects)
    overall_pos_pct = round(sentiment_counts.get("Positive", 0) / total_valid * 100, 2)
    overall_neu_pct = round(sentiment_counts.get("Neutral", 0) / total_valid * 100, 2)
    overall_neg_pct = round(sentiment_counts.get("Negative", 0) / total_valid * 100, 2)
    overall_mean = round(float(valid_aspects["sentiment_label"].mean()), 4)
    overall_sat_pct = round(((overall_mean + 1.0) / 2.0) * 100.0, 2)

    aspect_rows = []
    for key in ASPECT_KEYS:
        sub = valid_aspects[valid_aspects["aspect_key"] == key]
        full_sub = aspects_df[aspects_df["aspect_key"] == key]
        vc = sub["sentiment_name"].value_counts().to_dict()
        mean_score = float(sub["sentiment_label"].mean())
        aspect_rows.append(
            {
                "aspect_key": key,
                "aspect_label": ASPECT_LABELS[key],
                "valid_count": int(len(sub)),
                "missing_count": int(full_sub["has_missing_label"].sum()),
                "positive_count": int(vc.get("Positive", 0)),
                "neutral_count": int(vc.get("Neutral", 0)),
                "negative_count": int(vc.get("Negative", 0)),
                "positive_pct": round(vc.get("Positive", 0) / len(sub) * 100, 2),
                "neutral_pct": round(vc.get("Neutral", 0) / len(sub) * 100, 2),
                "negative_pct": round(vc.get("Negative", 0) / len(sub) * 100, 2),
                "mean_polarity": round(mean_score, 4),
                "satisfaction_pct": round(((mean_score + 1.0) / 2.0) * 100.0, 2),
                "avg_word_count": round(float(full_sub["word_count"].mean()), 2),
                "median_word_count": round(float(full_sub["word_count"].median()), 2),
            }
        )
    aspect_summary_df = pd.DataFrame(aspect_rows).sort_values("mean_polarity", ascending=False)

    # 2. Student Segment Summary
    segment_counts = students_df["satisfaction_segment"].value_counts().to_dict()

    # 3. Aspect Correlation Matrix
    label_cols = [f"{k}_label" for k in ASPECT_KEYS]
    corr_df = students_df[label_cols].corr().round(4)
    corr_df.index = [ASPECT_LABELS[k] for k in ASPECT_KEYS]
    corr_df.columns = [ASPECT_LABELS[k] for k in ASPECT_KEYS]

    # 4. Comment Depth vs Sentiment
    depth_sent = (
        valid_aspects.groupby(["detail_tier", "sentiment_name"])
        .size()
        .unstack(fill_value=0)
        .reindex(["Single-Word", "Brief (2-5 words)", "Detailed (6-20 words)", "In-Depth (21+ words)"])
    )
    word_stats_by_sent = (
        valid_aspects.groupby("sentiment_name")["word_count"]
        .agg(["count", "mean", "median", "max"])
        .round(2)
        .to_dict(orient="index")
    )

    # 5. Theme Summary (excluding generic "General Rating Only" where looking for actionable themes)
    theme_counter: Counter[tuple[str, str, str]] = Counter()
    for _, row in valid_aspects.iterrows():
        for th in str(row["detected_themes"]).split(" | "):
            if th and th != "General Rating Only":
                theme_counter[(row["aspect_label"], th, row["sentiment_name"])] += 1

    theme_rows = []
    unique_themes = {(a, t) for (a, t, _) in theme_counter.keys()}
    for a_lbl, th in sorted(unique_themes):
        pos = theme_counter[(a_lbl, th, "Positive")]
        neu = theme_counter[(a_lbl, th, "Neutral")]
        neg = theme_counter[(a_lbl, th, "Negative")]
        tot = pos + neu + neg
        theme_rows.append(
            {
                "aspect": a_lbl,
                "theme": th,
                "total": tot,
                "positive": pos,
                "neutral": neu,
                "negative": neg,
                "negative_share_pct": round(neg / tot * 100, 1) if tot else 0.0,
            }
        )
    theme_summary_df = pd.DataFrame(theme_rows).sort_values("total", ascending=False)

    # 6. Top n-grams by polarity
    top_ngrams = {
        "Positive": extract_top_ngrams(
            valid_aspects.loc[valid_aspects["sentiment_name"] == "Positive", "ml_text"],
            ngram_range=(1, 2),
            top_n=12,
        ),
        "Neutral": extract_top_ngrams(
            valid_aspects.loc[valid_aspects["sentiment_name"] == "Neutral", "ml_text"],
            ngram_range=(1, 2),
            top_n=12,
        ),
        "Negative": extract_top_ngrams(
            valid_aspects.loc[valid_aspects["sentiment_name"] == "Negative", "ml_text"],
            ngram_range=(1, 2),
            top_n=12,
        ),
    }

    if save_charts:
        # Chart 1: Aspect Sentiment Composition (Stacked Horizontal Bar)
        plot_df = aspect_summary_df.sort_values("positive_pct", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        y = np.arange(len(plot_df))
        ax.barh(y, plot_df["positive_pct"], color=THEME["success"], label="Positive (+1)")
        ax.barh(
            y,
            plot_df["neutral_pct"],
            left=plot_df["positive_pct"],
            color=THEME["warning"],
            label="Neutral (0)",
        )
        ax.barh(
            y,
            plot_df["negative_pct"],
            left=plot_df["positive_pct"] + plot_df["neutral_pct"],
            color=THEME["negative"],
            label="Negative (-1)",
        )
        ax.set_yticks(y)
        ax.set_yticklabels(plot_df["aspect_label"])
        ax.set_xlabel("Percentage of Labeled Responses (%)")
        ax.set_title("Sentiment Composition Across All 6 University Feedback Aspects", pad=28)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=True,
            facecolor=THEME["card"],
        )
        for i, (_, r) in enumerate(plot_df.iterrows()):
            ax.text(
                r["positive_pct"] / 2,
                i,
                f"{r['positive_pct']:.1f}%",
                va="center",
                ha="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )
            if r["negative_pct"] >= 6:
                ax.text(
                    100 - r["negative_pct"] / 2,
                    i,
                    f"{r['negative_pct']:.1f}%",
                    va="center",
                    ha="center",
                    color="white",
                    fontweight="bold",
                    fontsize=8.5,
                )
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "01_aspect_sentiment_composition.png", dpi=180)
        plt.close(fig)

        pfig1 = go.Figure()
        for col_name, label, color in [
            ("positive_pct", "Positive (+1)", THEME["success"]),
            ("neutral_pct", "Neutral (0)", THEME["warning"]),
            ("negative_pct", "Negative (-1)", THEME["negative"]),
        ]:
            pfig1.add_trace(
                go.Bar(
                    y=plot_df["aspect_label"],
                    x=plot_df[col_name],
                    name=label,
                    orientation="h",
                    marker_color=color,
                    text=[f"{v:.1f}%" for v in plot_df[col_name]],
                    textposition="inside",
                )
            )
        pfig1.update_layout(barmode="stack", xaxis_title="Share of Valid Responses (%)")
        style_plotly_fig(pfig1, "Sentiment Composition by Feedback Aspect")
        pfig1.write_html(EDA_CHARTS_DIR / "01_aspect_sentiment_composition.html")

        # Chart 2: Aspect Satisfaction Score & Negative Rate Comparison
        rank_df = aspect_summary_df.sort_values("satisfaction_pct", ascending=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        bars1 = ax1.barh(rank_df["aspect_label"], rank_df["satisfaction_pct"], color=THEME["primary"])
        ax1.set_xlim(0, 100)
        ax1.set_xlabel("Satisfaction Index (0-100 Scale)")
        ax1.set_title("Overall Satisfaction Index by Aspect")
        for bar, val in zip(bars1, rank_df["satisfaction_pct"]):
            ax1.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)

        neg_rank = aspect_summary_df.sort_values("negative_pct", ascending=True)
        bars2 = ax2.barh(neg_rank["aspect_label"], neg_rank["negative_pct"], color=THEME["negative"])
        ax2.set_xlim(0, max(28, neg_rank["negative_pct"].max() + 5))
        ax2.set_xlabel("Negative Feedback Share (%)")
        ax2.set_title("Pain-Point Concentration (Negative %)")
        for bar, val in zip(bars2, neg_rank["negative_pct"]):
            ax2.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "02_aspect_satisfaction_vs_negatives.png", dpi=180)
        plt.close(fig)

        # Chart 3: Student-Level Satisfaction Distribution & Segments
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        ax1.hist(students_df["student_satisfaction_pct"], bins=10, color=THEME["primary"], edgecolor=THEME["card"])
        ax1.axvline(students_df["student_satisfaction_pct"].mean(), color=THEME["negative"], linestyle="--", linewidth=2, label=f"Mean: {students_df['student_satisfaction_pct'].mean():.1f}%")
        ax1.set_title("Distribution of Student Satisfaction Index (%)")
        ax1.set_xlabel("Student Satisfaction Index (0-100%)")
        ax1.set_ylabel("Number of Students")
        ax1.legend()

        seg_order = ["All-Positive", "Generally Satisfied", "Mixed Experience", "Dissatisfied / At-Risk"]
        seg_vals = [segment_counts.get(s, 0) for s in seg_order]
        seg_colors = [THEME["success"], THEME["primary"], THEME["warning"], THEME["negative"]]
        bars_s = ax2.bar(seg_order, seg_vals, color=seg_colors)
        ax2.set_title("Student Respondent Satisfaction Segments")
        ax2.set_ylabel("Students")
        ax2.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars_s, seg_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1, str(val), ha="center", fontweight="bold")
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "03_student_satisfaction_segments.png", dpi=180)
        plt.close(fig)

        # Chart 4: Aspect Correlation Heatmap
        fig, ax = plt.subplots(figsize=(7.5, 6))
        cmap = sns.diverging_palette(20, 140, as_cmap=True)
        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            center=0,
            vmin=-0.2,
            vmax=1.0,
            square=True,
            linewidths=0.8,
            ax=ax,
        )
        ax.set_title("Inter-Aspect Rating Correlation Matrix (Pearson r)")
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "04_aspect_correlation_heatmap.png", dpi=180)
        plt.close(fig)

        # Chart 5: Comment Length vs Sentiment Polarity
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.1))
        order_sent = ["Positive", "Neutral", "Negative"]
        sent_pal_map = {
            "Positive": THEME["success"],
            "Neutral": THEME["warning"],
            "Negative": THEME["negative"],
        }
        pal_sent = [sent_pal_map[s] for s in order_sent]
        sns.boxplot(
            data=valid_aspects,
            x="sentiment_name",
            y="word_count",
            order=order_sent,
            palette=sent_pal_map,
            hue="sentiment_name",
            legend=False,
            ax=ax1,
        )
        ax1.set_title("Comment Word Count by Sentiment Polarity", pad=12)
        ax1.set_xlabel("Sentiment")
        ax1.set_ylabel("Words per Comment")
        ax1.set_ylim(0, 65)

        depth_pct = depth_sent.div(depth_sent.sum(axis=1), axis=0) * 100
        depth_pct[["Positive", "Neutral", "Negative"]].plot(
            kind="bar",
            stacked=True,
            color=pal_sent,
            ax=ax2,
        )
        ax2.set_title("Sentiment Share by Comment Detail Tier", pad=26)
        ax2.set_xlabel("Detail Tier")
        ax2.set_ylabel("Share (%)")
        ax2.tick_params(axis="x", rotation=15)
        ax2.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=True,
            facecolor=THEME["card"],
        )
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "05_comment_length_vs_sentiment.png", dpi=180)
        plt.close(fig)

        # Chart 6: Top Actionable Themes (Total Mentions & Negative Share)
        top_th = theme_summary_df[theme_summary_df["theme"] != "General Feedback"].head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, 6))
        labels_th = [f"{r['aspect']}: {r['theme']}" for _, r in top_th.iterrows()]
        y_th = np.arange(len(top_th))
        ax.barh(y_th, top_th["positive"], color=THEME["success"], label="Positive")
        ax.barh(y_th, top_th["neutral"], left=top_th["positive"], color=THEME["warning"], label="Neutral")
        ax.barh(
            y_th,
            top_th["negative"],
            left=top_th["positive"] + top_th["neutral"],
            color=THEME["negative"],
            label="Negative",
        )
        ax.set_yticks(y_th)
        ax.set_yticklabels(labels_th, fontsize=9.5)
        ax.set_xlabel("Number of Mentions")
        ax.set_title("Top 12 Recurring Specific Themes by Sentiment Breakdown", pad=26)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=True,
            facecolor=THEME["card"],
        )
        plt.tight_layout()
        plt.savefig(EDA_CHARTS_DIR / "06_top_themes_sentiment.png", dpi=180)
        plt.close(fig)

    summary = {
        "dataset_scope": {
            "raw_student_rows": cleaning_report["raw_student_rows"],
            "cleaned_student_rows": len(students_df),
            "cleaned_aspect_records": len(aspects_df),
            "valid_labeled_aspect_records": total_valid,
            "missing_label_records": int(aspects_df["has_missing_label"].sum()),
        },
        "overall_metrics": {
            "positive_count": int(sentiment_counts.get("Positive", 0)),
            "neutral_count": int(sentiment_counts.get("Neutral", 0)),
            "negative_count": int(sentiment_counts.get("Negative", 0)),
            "positive_pct": overall_pos_pct,
            "neutral_pct": overall_neu_pct,
            "negative_pct": overall_neg_pct,
            "overall_mean_polarity": overall_mean,
            "overall_satisfaction_pct": overall_sat_pct,
            "student_mean_satisfaction_pct": round(float(students_df["student_satisfaction_pct"].mean()), 2),
        },
        "aspect_summary": aspect_summary_df.to_dict(orient="records"),
        "student_segments": segment_counts,
        "correlation_matrix": corr_df.to_dict(),
        "word_count_by_sentiment": word_stats_by_sent,
        "detail_tier_sentiment": depth_sent.to_dict(orient="index"),
        "top_themes": theme_summary_df.head(20).to_dict(orient="records"),
        "top_ngrams_by_sentiment": top_ngrams,
    }

    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    eda_res = run_eda(save_charts=True)
    print("=== PHASE 3: EDA COMPLETE ===")
    print("Overall metrics:", eda_res["overall_metrics"])
    print("Student segments:", eda_res["student_segments"])
    print("Word count by sentiment:", eda_res["word_count_by_sentiment"])
    print("\nAspect summary (sorted by mean polarity):")
    for row in eda_res["aspect_summary"]:
        print(
            f"  {row['aspect_label']:20s} | n={row['valid_count']} | "
            f"Sat={row['satisfaction_pct']:5.1f}% | +1={row['positive_pct']:5.1f}% | "
            f"0={row['neutral_pct']:4.1f}% | -1={row['negative_pct']:5.1f}% | "
            f"AvgWords={row['avg_word_count']:.1f}"
        )
