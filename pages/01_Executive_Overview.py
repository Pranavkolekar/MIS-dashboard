"""Page 1: Executive Overview of Student Feedback & Satisfaction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    build_aspect_stacked_bar,
    build_satisfaction_lollipop_or_bar,
    build_sentiment_donut,
    build_theme_breakdown_bar,
)
from utils.data_loader import (
    load_cleaned_aspect_data,
    load_cleaned_student_data,
    load_cleaning_summary,
)
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    compute_aspect_stats_table,
    init_page,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Executive Overview", page_icon="📊", nav_key="p01")

render_page_hero(
    eyebrow="Page 01 · Executive Overview",
    title="Institutional Satisfaction & Sentiment Overview",
    subtitle=(
        "Consolidated metrics across all 6 university feedback pillars, highlighting top strengths, "
        "critical pain points, and audited data quality metrics."
    ),
)

students_df = load_cleaned_student_data()
aspects_df = load_cleaned_aspect_data()
cleaning_summary = load_cleaning_summary()

filter_state = render_filter_navbar(aspects_df, page_key="p01")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

valid_df = filtered_aspects[filtered_aspects["sentiment_label"].notna()].copy()
if not valid_df.empty:
    valid_df["sentiment_label"] = valid_df["sentiment_label"].astype(int)

aspect_stats = compute_aspect_stats_table(filtered_aspects)
total_valid = len(valid_df)
all_pos_students = (
    int((filtered_students["satisfaction_segment"] == "All-Positive").sum())
    if not filtered_students.empty
    else 0
)

if total_valid == 0 or aspect_stats.empty:
    render_kpi_row(
        [
            {
                "label": "Matching Student Responses",
                "value": f"{len(filtered_students):,}",
                "delta": "No labeled feedback matches current filters",
            },
            {
                "label": "Overall Satisfaction Index",
                "value": "N/A",
                "delta": "Adjust filters or click Reset ↺",
            },
            {
                "label": "Positive vs. Negative Share",
                "value": "0.0%",
                "delta": "0 Positive · 0 Neutral · 0 Negative",
            },
            {
                "label": "Top Improvement Priority",
                "value": "—",
                "delta": "No records in current slice",
            },
        ]
    )
    st.info("No feedback records match the current filter selection. Adjust filters or click Reset ↺ above.")
else:
    best_aspect = aspect_stats.sort_values("satisfaction_pct", ascending=False).iloc[0]
    weakest_aspect = aspect_stats.sort_values("negative_pct", ascending=False).iloc[0]
    highest_neutral = aspect_stats.sort_values("neutral_pct", ascending=False).iloc[0]

    pos_count = int((valid_df["sentiment_label"] == 1).sum())
    neu_count = int((valid_df["sentiment_label"] == 0).sum())
    neg_count = int((valid_df["sentiment_label"] == -1).sum())
    mean_polarity = float(valid_df["sentiment_label"].mean())
    overall_sat_pct = ((mean_polarity + 1.0) / 2.0) * 100.0

    render_kpi_row(
        [
            {
                "label": "Unique Student Responses",
                "value": f"{len(filtered_students):,}",
                "delta": f"{cleaning_summary.get('raw_student_rows', 185)} raw rows · {cleaning_summary.get('normalized_duplicate_rows_removed', 14)} duplicates merged",
            },
            {
                "label": "Overall Satisfaction Index",
                "value": f"{overall_sat_pct:.1f}%",
                "delta": f"Mean polarity {mean_polarity:+.3f} on [-1, +1] scale",
                "tone": "positive" if overall_sat_pct >= 65 else ("warning" if overall_sat_pct >= 45 else "negative"),
            },
            {
                "label": "Positive vs. Negative Share",
                "value": f"{pos_count / total_valid * 100:.1f}%",
                "delta": f"{pos_count} Positive · {neu_count} Neutral · {neg_count} Negative",
                "tone": "positive" if pos_count >= neg_count else "negative",
            },
            {
                "label": "Top Improvement Priority",
                "value": str(weakest_aspect["aspect_label"]),
                "delta": f"{weakest_aspect['negative_pct']:.1f}% negative ({int(weakest_aspect['negative_count'])} complaints)",
                "tone": "negative" if weakest_aspect["negative_pct"] > 0 else "default",
            },
        ]
    )

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

c1, c2 = st.columns([1.4, 1])
with c1:
    st.plotly_chart(
        build_aspect_stacked_bar(aspect_stats, "Sentiment Composition Across Selected Feedback Aspects"),
        width="stretch",
        key="p01_chart_stacked",
    )
with c2:
    st.plotly_chart(
        build_sentiment_donut(valid_df, f"Overall Polarity Split (n = {total_valid} Valid Ratings)"),
        width="stretch",
        key="p01_chart_donut",
    )

c3, c4 = st.columns([1, 1.2])
with c3:
    st.plotly_chart(
        build_satisfaction_lollipop_or_bar(
            aspect_stats,
            metric_col="satisfaction_pct",
            title="Satisfaction Index Ranking (0–100 Scale)",
        ),
        width="stretch",
        key="p01_chart_rank",
    )
with c4:
    st.plotly_chart(
        build_theme_breakdown_bar(
            filtered_aspects,
            title="Most Frequent Actionable Themes Across Feedback",
            top_n=10,
        ),
        width="stretch",
        key="p01_chart_themes",
    )

if not aspect_stats.empty:
    best_aspect = aspect_stats.sort_values("satisfaction_pct", ascending=False).iloc[0]
    weakest_aspect = aspect_stats.sort_values("negative_pct", ascending=False).iloc[0]
    highest_neutral = aspect_stats.sort_values("neutral_pct", ascending=False).iloc[0]

    st.markdown("### Key Measured Insights")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        render_insight_card(
            "Leading Strength",
            f"{best_aspect['aspect_label']} leads the current selection with a {best_aspect['satisfaction_pct']:.1f}% satisfaction index ({best_aspect['positive_pct']:.1f}% positive, {best_aspect['negative_pct']:.1f}% negative).",
            tone="success",
        )
    with ic2:
        render_insight_card(
            "Highest Neutrality",
            f"{highest_neutral['aspect_label']} records {highest_neutral['neutral_pct']:.1f}% neutral responses ({int(highest_neutral['neutral_count'])} entries) in the active filter slice.",
            tone="warning",
        )
    with ic3:
        render_insight_card(
            "Highest Friction Pillar",
            f"{weakest_aspect['aspect_label']} draws {weakest_aspect['negative_pct']:.1f}% negative ratings ({int(weakest_aspect['negative_count'])} entries) in the current selection.",
            tone="negative",
        )

    st.markdown("### Aspect Performance Summary Table")
    display_table = aspect_stats[
        [
            "aspect_label",
            "valid_count",
            "missing_count",
            "positive_count",
            "neutral_count",
            "negative_count",
            "positive_pct",
            "negative_pct",
            "mean_polarity",
            "satisfaction_pct",
            "avg_word_count",
        ]
    ].rename(
        columns={
            "aspect_label": "Aspect",
            "valid_count": "Valid (n)",
            "missing_count": "Missing",
            "positive_count": "Positive",
            "neutral_count": "Neutral",
            "negative_count": "Negative",
            "positive_pct": "Positive %",
            "negative_pct": "Negative %",
            "mean_polarity": "Mean (-1..1)",
            "satisfaction_pct": "Satisfaction %",
            "avg_word_count": "Avg Words",
        }
    ).sort_values("Satisfaction %", ascending=False)
    st.dataframe(display_table, width="stretch", hide_index=True)

with st.expander("Data Cleaning & Audit Ledger (Raw vs. Cleaned Transparency)"):
    st.write(
        f"- **Deduplication:** {cleaning_summary.get('normalized_duplicate_rows_removed', 14)} normalized duplicate student rows "
        f"were merged into their canonical submissions (`{cleaning_summary.get('raw_student_rows', 185)}` → `{cleaning_summary.get('cleaned_student_rows', 171)}` unique students; "
        f"`{all_pos_students}` students in the active slice rated every valid aspect Positive)."
    )
    st.write("- **Missing Labels Preserved:** 5 aspect cells with blank labels in the source Excel file are kept as `Unlabeled` (`has_missing_label=True`) rather than silently imputed.")
    st.write("- **Flagged Raw Label Anomalies:** 4 entries where the raw numeric label contradicts the explicit wording (e.g. Row 186 `THEY IS NO PROBLEM WITH THEM` labeled `-1`) are flagged for transparency.")
    anoms = filtered_aspects[filtered_aspects["is_label_anomaly_suspect"]][
        ["student_id", "raw_excel_row", "aspect_label", "sentiment_name", "clean_comment", "anomaly_reason"]
    ]
    if not anoms.empty:
        st.dataframe(anoms, width="stretch", hide_index=True)
