"""Page 2: Teaching & Course Content Analytics (Core Academic Delivery)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import THEME
from utils.charts import (
    apply_chart_theme,
    build_aspect_stacked_bar,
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

init_page("Teaching & Course Content", page_icon="🎓", nav_key="p02")

render_page_hero(
    eyebrow="Page 02 · Academic Delivery Pillars",
    title="Teaching & Course Content Analytics",
    subtitle=(
        "Deep-dive into classroom instruction, faculty interaction, punctuality, curriculum depth, "
        "and study material availability. (Adapted directly from the dataset's two academic core columns.)"
    ),
)

students_df = load_cleaned_student_data()
aspects_df = load_cleaned_aspect_data()

filter_state = render_filter_navbar(aspects_df, page_key="p02")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

acad_df = filtered_aspects[filtered_aspects["aspect_key"].isin(["teaching", "coursecontent"])].copy()
acad_stats = compute_aspect_stats_table(acad_df)

teach_sub = acad_stats[acad_stats["aspect_key"] == "teaching"]
content_sub = acad_stats[acad_stats["aspect_key"] == "coursecontent"]
teach_row = teach_sub.iloc[0] if not teach_sub.empty else None
content_row = content_sub.iloc[0] if not content_sub.empty else None

# Joint agreement between Teaching and Course Content across matching students
both_selected = (
    "teaching" in filter_state["categories"]
    and "coursecontent" in filter_state["categories"]
)
both_valid = (
    filtered_students.dropna(subset=["teaching_label", "coursecontent_label"]).copy()
    if both_selected
    else filtered_students.iloc[0:0].copy()
)
both_positive_pct = (
    float(((both_valid["teaching_label"] == 1) & (both_valid["coursecontent_label"] == 1)).mean() * 100.0)
    if not both_valid.empty
    else None
)

render_kpi_row(
    [
        {
            "label": "Teaching Satisfaction",
            "value": f"{teach_row['satisfaction_pct']:.1f}%" if teach_row is not None else "—",
            "delta": (
                f"{teach_row['positive_pct']:.1f}% Pos · {teach_row['neutral_pct']:.1f}% Neu · {teach_row['negative_pct']:.1f}% Neg"
                if teach_row is not None
                else "Filtered out / 0 matching records"
            ),
            "tone": "positive" if teach_row is not None else "default",
        },
        {
            "label": "Course Content Satisfaction",
            "value": f"{content_row['satisfaction_pct']:.1f}%" if content_row is not None else "—",
            "delta": (
                f"{content_row['positive_pct']:.1f}% Pos · {content_row['neutral_pct']:.1f}% Neu · {content_row['negative_pct']:.1f}% Neg"
                if content_row is not None
                else "Filtered out / 0 matching records"
            ),
            "tone": (
                "warning"
                if (content_row is not None and content_row["negative_pct"] >= 15)
                else ("positive" if content_row is not None else "default")
            ),
        },
        {
            "label": "Joint Academic Alignment",
            "value": f"{both_positive_pct:.1f}%" if both_positive_pct is not None else "N/A",
            "delta": "Matching students rating BOTH Teaching & Content positive",
        },
        {
            "label": "Avg Descriptive Depth",
            "value": (
                f"{teach_row['avg_word_count']:.1f}" if teach_row is not None else "—"
            )
            + " / "
            + (f"{content_row['avg_word_count']:.1f}" if content_row is not None else "—"),
            "delta": "Mean words (Teaching / Course Content)",
        },
    ]
)

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(
        build_theme_breakdown_bar(
            acad_df[acad_df["aspect_key"] == "teaching"],
            title="Teaching Feedback Themes (Punctuality, Interaction, Delivery)",
            top_n=8,
        ),
        width="stretch",
        key="p02_chart_teach_themes",
    )
with col2:
    st.plotly_chart(
        build_theme_breakdown_bar(
            acad_df[acad_df["aspect_key"] == "coursecontent"],
            title="Course Content Themes (Depth, Materials, Relevance)",
            top_n=8,
        ),
        width="stretch",
        key="p02_chart_content_themes",
    )

col3, col4 = st.columns([1.15, 1])
with col3:
    st.plotly_chart(
        build_aspect_stacked_bar(acad_stats, "Teaching vs. Course Content Polarity Balance"),
        width="stretch",
        key="p02_chart_stacked",
    )
with col4:
    # Heatmap / grouped bar showing Course Content sentiment across Teaching ratings
    cross_tab = pd.crosstab(
        both_valid["teaching_label"].map({1: "Positive Teaching", 0: "Neutral Teaching", -1: "Negative Teaching"}),
        both_valid["coursecontent_label"].map({1: "Positive Content", 0: "Neutral Content", -1: "Negative Content"}),
    )
    if cross_tab.empty:
        st.plotly_chart(
            empty_chart_notice(title="How Course Content Ratings Pair With Teaching Ratings"),
            width="stretch",
            key="p02_chart_cross_empty",
        )
    else:
        cross_long = cross_tab.reset_index().melt(id_vars="teaching_label", var_name="Course Content", value_name="Students")
        fig_cross = px.bar(
            cross_long,
            x="teaching_label",
            y="Students",
            color="Course Content",
            barmode="group",
            color_discrete_map={
                "Positive Content": THEME["success"],
                "Neutral Content": THEME["warning"],
                "Negative Content": THEME["negative"],
            },
        )
        fig_cross.update_xaxes(title="Student's Teaching Rating")
        fig_cross.update_yaxes(title="Student Count")
        st.plotly_chart(
            apply_chart_theme(fig_cross, "How Course Content Ratings Pair With Teaching Ratings", height=380),
            width="stretch",
            key="p02_chart_cross",
        )

ic1, ic2 = st.columns(2)
with ic1:
    render_insight_card(
        "Teaching Pattern: Punctual but Uneven Interaction",
        "Neutral and negative teaching reviews repeatedly credit faculty punctuality while flagging one-way slide delivery, pacing speed, insufficient interaction with struggling students, or inconsistent experience across instructors.",
        tone="warning",
    )
with ic2:
    render_insight_card(
        "Course Content Pattern: Depth & Practicality Requests",
        "Negative course content comments point to superficial coverage, heavy reliance on slides rather than textbooks/industry skills (e.g., Linux/GitHub/practical courses), and delayed PPT/material uploads.",
        tone="negative",
    )

st.markdown("### Substantive Student Voices (Teaching & Course Content)")
f1, f2, f3 = st.columns([1, 1.2, 1.2])
with f1:
    sel_aspect = st.selectbox("Pillar", ["Both", "Teaching", "Course Content"])
with f2:
    voice_scope_opts = ["All Matching", "Critical (Neutral & Negative)", "Positive Only", "Negative Only", "Neutral Only"]
    default_scope_idx = 0 if filter_state.get("is_rating_filtered", False) else 1
    sel_voice_scope = st.selectbox("Voice Focus", voice_scope_opts, index=default_scope_idx)
with f3:
    default_desc_only = not filter_state.get("is_tier_filtered", False)
    hide_generic = st.checkbox("Show descriptive comments only (>= 4 words)", value=default_desc_only)

voice_df = acad_df.copy()
if sel_aspect != "Both":
    voice_df = voice_df[voice_df["aspect_label"] == sel_aspect]
if sel_voice_scope == "Critical (Neutral & Negative)":
    voice_df = voice_df[voice_df["sentiment_name"].isin(["Neutral", "Negative"])]
elif sel_voice_scope == "Positive Only":
    voice_df = voice_df[voice_df["sentiment_name"] == "Positive"]
elif sel_voice_scope == "Negative Only":
    voice_df = voice_df[voice_df["sentiment_name"] == "Negative"]
elif sel_voice_scope == "Neutral Only":
    voice_df = voice_df[voice_df["sentiment_name"] == "Neutral"]
if hide_generic:
    voice_df = voice_df[voice_df["word_count"] >= 4]
voice_df = voice_df.sort_values(["sentiment_label", "word_count"], ascending=[True, False], na_position="last")

render_feedback_cards(voice_df, max_items=15)
