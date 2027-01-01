"""Page 3: Examinations, Lab Work, Library & Extracurricular Analytics."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config import THEME
from utils.charts import (
    apply_chart_theme,
    build_aspect_stacked_bar,
    build_satisfaction_lollipop_or_bar,
    build_theme_breakdown_bar,
    empty_chart_notice,
)
from utils.data_loader import load_cleaned_aspect_data, load_cleaned_student_data
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    compute_aspect_stats_table,
    init_page,
    render_feedback_cards,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Exams, Labs & Campus", page_icon="🧪", nav_key="p03")

render_page_hero(
    eyebrow="Page 03 · Assessment & Campus Services",
    title="Examinations, Lab Work, Library & Extracurricular Analytics",
    subtitle=(
        "Diagnostic breakdown of assessment policies, hands-on laboratory quality, library resources, "
        "and campus extracurricular life—identifying exact operational bottlenecks."
    ),
)

aspects_df = load_cleaned_aspect_data()
students_df = load_cleaned_student_data()

filter_state = render_filter_navbar(aspects_df, page_key="p03")
filtered_aspects, _ = apply_navbar_filters(aspects_df, students_df, filter_state)

ops_keys = ["examination", "labwork", "library_facilities", "extracurricular"]
ops_df = filtered_aspects[filtered_aspects["aspect_key"].isin(ops_keys)].copy()
ops_stats = compute_aspect_stats_table(ops_df)

kpi_cards = []
for key, label in [
    ("examination", "Examination Satisfaction"),
    ("labwork", "Lab Work Satisfaction"),
    ("library_facilities", "Library Satisfaction"),
    ("extracurricular", "Extracurricular Satisfaction"),
]:
    row_sub = ops_stats[ops_stats["aspect_key"] == key]
    if row_sub.empty:
        kpi_cards.append(
            {
                "label": label,
                "value": "—",
                "delta": "Filtered out / 0 matching records",
                "tone": "default",
            }
        )
    else:
        row = row_sub.iloc[0]
        tone = "negative" if row["negative_pct"] >= 16 else ("positive" if row["satisfaction_pct"] >= 80 else "warning")
        kpi_cards.append(
            {
                "label": label,
                "value": f"{row['satisfaction_pct']:.1f}%",
                "delta": f"Neg: {row['negative_pct']:.1f}% ({int(row['negative_count'])}) · Neu: {row['neutral_pct']:.1f}%",
                "tone": tone,
            }
        )
render_kpi_row(kpi_cards)

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        build_aspect_stacked_bar(ops_stats, "Sentiment Comparison Across Operational Pillars"),
        width="stretch",
        key="p03_chart_stacked",
    )
with c2:
    st.plotly_chart(
        build_satisfaction_lollipop_or_bar(
            ops_stats,
            metric_col="negative_pct",
            title="Pain-Point Concentration (Negative Feedback %)",
            color_hex=THEME["negative"],
        ),
        width="stretch",
        key="p03_chart_neg",
    )

# Priority quadrant: Negative % vs Average Comment Length (shows both complaint rate and intensity)
if ops_stats.empty:
    st.plotly_chart(
        empty_chart_notice("No operational pillar records match the active filter selection.", title="Operational Priority Matrix"),
        width="stretch",
        key="p03_chart_quad_empty",
    )
else:
    fig_quad = px.scatter(
        ops_stats,
        x="negative_pct",
        y="avg_word_count",
        size="valid_count",
        color="aspect_label",
        text="aspect_label",
        color_discrete_sequence=[THEME["primary"], THEME["negative"], THEME["warning"], THEME["success"]],
    )
    fig_quad.update_traces(textposition="top center")
    x_min, x_max = float(ops_stats["negative_pct"].min()), float(ops_stats["negative_pct"].max())
    y_min, y_max = float(ops_stats["avg_word_count"].min()), float(ops_stats["avg_word_count"].max())
    fig_quad.update_xaxes(title="Negative Feedback Rate (%)", range=[max(0.0, x_min - 2.5), x_max + 3.5])
    fig_quad.update_yaxes(title="Average Words per Comment", range=[max(0.0, y_min - 0.8), y_max + 1.1])
    st.plotly_chart(
        apply_chart_theme(fig_quad, "Operational Priority Matrix: Complaint Rate vs. Feedback Detail Intensity", height=390),
        width="stretch",
        key="p03_chart_quad",
    )

st.markdown("### Pillar-by-Pillar Theme Diagnostics")
tabs = st.tabs(["Lab Work", "Library Facilities", "Examination", "Extracurricular"])
tab_map = [
    ("labwork", "Lab Work", "Equipment gaps, outdated practicals, 3-hour session fatigue, and inconsistent CA/viva grading drive the highest negative share (20%+) across the dataset.", "negative"),
    ("library_facilities", "Library Facilities", "Students praise the quiet study environment and breadth of titles, but frequently report insufficient copies of core textbooks, 1-week borrowing limits, and strict rules/fines.", "warning"),
    ("examination", "Examination", "Exam structure and marks distribution (CA/MTE/ETE) receive praise, while negative/neutral notes center on strict paper checking, OMR/MCQ answer-key transparency, negative marking, and time limits.", "warning"),
    ("extracurricular", "Extracurricular", "Highest-rated pillar overall; the main recurring friction comes from attendance rules preventing participation during campus events and limited awareness/opportunities for day scholars.", "success"),
]

for tab, (key, label, insight_txt, tone) in zip(tabs, tab_map):
    with tab:
        sub = ops_df[ops_df["aspect_key"] == key].copy()
        tc1, tc2 = st.columns([1.2, 1])
        with tc1:
            st.plotly_chart(
                build_theme_breakdown_bar(sub, title=f"{label}: Recurring Themes by Sentiment", top_n=8),
                width="stretch",
                key=f"p03_chart_tab_{key}",
            )
        with tc2:
            render_insight_card(f"{label} Diagnostic Summary", insight_txt, tone=tone)
            if filter_state.get("is_rating_filtered") or filter_state.get("is_tier_filtered") or filter_state.get("search"):
                sub_crit = sub.sort_values(["sentiment_label", "word_count"], ascending=[True, False], na_position="last")
            else:
                sub_crit = sub[(sub["sentiment_name"].isin(["Negative", "Neutral"])) & (sub["word_count"] >= 4)].sort_values(
                    "word_count", ascending=False
                )
            render_feedback_cards(sub_crit, max_items=4)
