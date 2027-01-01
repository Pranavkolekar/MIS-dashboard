"""Page 4: Cross-Aspect Correlations & Student Segment Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import ASPECT_KEYS, ASPECT_LABELS, THEME
from utils.charts import (
    apply_chart_theme,
    build_correlation_heatmap,
    build_student_segment_chart,
    build_word_count_distribution,
    empty_chart_notice,
)
from utils.data_loader import load_cleaned_aspect_data, load_cleaned_student_data
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    init_page,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Cross-Aspect & Segments", page_icon="🧭", nav_key="p04")

render_page_hero(
    eyebrow="Page 04 · Respondent & Cross-Aspect Structure",
    title="Cross-Aspect Correlations & Student Satisfaction Segments",
    subtitle=(
        "Examines how satisfaction behaves across all 6 university dimensions at the student level, "
        "which pillars move together, and how comment depth relates to negative sentiment."
    ),
)

students_df = load_cleaned_student_data()
aspects_df = load_cleaned_aspect_data()

filter_state = render_filter_navbar(aspects_df, page_key="p04")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

valid_aspects = filtered_aspects[filtered_aspects["sentiment_label"].notna()].copy()
total_stu = len(filtered_students)

all_pos = int((filtered_students["satisfaction_segment"] == "All-Positive").sum()) if total_stu else 0
gen_sat = int((filtered_students["satisfaction_segment"] == "Generally Satisfied").sum()) if total_stu else 0
mixed = int((filtered_students["satisfaction_segment"] == "Mixed Experience").sum()) if total_stu else 0
at_risk = int((filtered_students["satisfaction_segment"] == "Dissatisfied / At-Risk").sum()) if total_stu else 0
multi_neg = int((filtered_students["negative_count"] >= 2).sum()) if total_stu else 0

denom = max(1, total_stu)
render_kpi_row(
    [
        {
            "label": "All-Positive Students",
            "value": f"{all_pos}",
            "delta": f"{all_pos / denom * 100:.1f}% rated every valid aspect +1" if total_stu else "0 matching students",
            "tone": "positive",
        },
        {
            "label": "Generally Satisfied",
            "value": f"{gen_sat}",
            "delta": f"{gen_sat / denom * 100:.1f}% (satisfaction 75%–99%)" if total_stu else "0 matching students",
            "tone": "positive",
        },
        {
            "label": "Mixed / At-Risk Students",
            "value": f"{mixed + at_risk}",
            "delta": f"{mixed} Mixed · {at_risk} Dissatisfied (<50% index)",
            "tone": "warning",
        },
        {
            "label": "Multi-Pain-Point Students",
            "value": f"{multi_neg}",
            "delta": f"{multi_neg / denom * 100:.1f}% reported >= 2 negative aspects" if total_stu else "0 matching students",
            "tone": "negative",
        },
    ]
)

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        build_student_segment_chart(filtered_students, "Student-Level Satisfaction Segmentation"),
        width="stretch",
        key="p04_chart_segments",
    )
with c2:
    if filtered_students.empty:
        st.plotly_chart(
            empty_chart_notice(title="Distribution of Per-Student Satisfaction Scores"),
            width="stretch",
            key="p04_chart_hist_empty",
        )
    else:
        fig_hist = px.histogram(
            filtered_students,
            x="student_satisfaction_pct",
            nbins=12,
            color_discrete_sequence=[THEME["primary"]],
        )
        fig_hist.update_xaxes(title="Student Satisfaction Index (0–100%)")
        fig_hist.update_yaxes(title="Number of Students")
        st.plotly_chart(
            apply_chart_theme(fig_hist, "Distribution of Per-Student Satisfaction Scores", height=375, has_legend=False),
            width="stretch",
            key="p04_chart_hist",
        )

label_cols = [f"{k}_label" for k in ASPECT_KEYS]
c3, c4 = st.columns(2)
with c3:
    if len(filtered_students) < 3:
        st.plotly_chart(
            empty_chart_notice(
                "Need at least 3 matching students to compute cross-aspect correlations.",
                title="Inter-Aspect Rating Correlation (Pearson r)",
            ),
            width="stretch",
            key="p04_chart_corr_empty",
        )
    else:
        corr_df = filtered_students[label_cols].corr().round(3)
        corr_df.index = [ASPECT_LABELS[k] for k in ASPECT_KEYS]
        corr_df.columns = [ASPECT_LABELS[k] for k in ASPECT_KEYS]
        st.plotly_chart(
            build_correlation_heatmap(corr_df, "Inter-Aspect Rating Correlation (Pearson r)"),
            width="stretch",
            key="p04_chart_corr",
        )
with c4:
    st.plotly_chart(
        build_word_count_distribution(valid_aspects, "Comment Word Count Distribution by Sentiment"),
        width="stretch",
        key="p04_chart_words",
    )

def _safe_median(s: pd.Series) -> str:
    return f"{s.median():.0f}" if not s.empty else "—"

med_pos = _safe_median(valid_aspects.loc[valid_aspects["sentiment_name"] == "Positive", "word_count"])
med_neu = _safe_median(valid_aspects.loc[valid_aspects["sentiment_name"] == "Neutral", "word_count"])
med_neg = _safe_median(valid_aspects.loc[valid_aspects["sentiment_name"] == "Negative", "word_count"])

ic1, ic2 = st.columns(2)
with ic1:
    render_insight_card(
        "Empirical Insight: Criticism Drives Detail",
        f"In the current selection, median comment length is {med_pos} words for Positive, {med_neu} words for Neutral, and {med_neg} words for Negative feedback—showing how dissatisfied students articulate specific actionable causes.",
        tone="warning",
    )
with ic2:
    render_insight_card(
        "Cross-Aspect Independence vs. Academic Coupling",
        "Teaching and Lab Work show the strongest pairwise correlation, followed by Teaching and Extracurricular. Examination ratings correlate very weakly with other pillars (r <= 0.08), indicating exam grievances are driven by assessment policy independently of classroom experience.",
        tone="default",
    )

st.markdown("### Compare Student Satisfaction Segments")
all_seg_choices = ["All-Positive", "Generally Satisfied", "Mixed Experience", "Dissatisfied / At-Risk"]
default_segs = (
    [s for s in all_seg_choices if s in filter_state["segments"]]
    if filter_state.get("is_segment_filtered")
    else ["Mixed Experience", "Dissatisfied / At-Risk"]
)
seg_filter = st.multiselect(
    "Filter Student Segments",
    all_seg_choices,
    default=default_segs,
    key=f"p04_seg_table_{'_'.join(default_segs)}",
)
seg_df = filtered_students[filtered_students["satisfaction_segment"].isin(seg_filter)] if seg_filter else filtered_students

cols_show = [
    "student_id",
    "raw_excel_row",
    "student_satisfaction_pct",
    "satisfaction_segment",
    "positive_count",
    "neutral_count",
    "negative_count",
    "total_words",
    "teaching_label",
    "coursecontent_label",
    "examination_label",
    "labwork_label",
    "library_facilities_label",
    "extracurricular_label",
]
st.dataframe(
    seg_df[cols_show].sort_values("student_satisfaction_pct", ascending=True),
    width="stretch",
    hide_index=True,
)
