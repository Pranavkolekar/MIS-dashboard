"""Page 6: Detailed Feedback Explorer with Synchronized Navbar Filters & CSV Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import build_sentiment_donut
from utils.data_loader import load_cleaned_aspect_data, load_cleaned_student_data
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    init_page,
    render_feedback_cards,
    render_kpi_row,
    render_page_hero,
)

init_page("Feedback Explorer", page_icon="🔎", nav_key="p06")

render_page_hero(
    eyebrow="Page 06 · Detailed Record Examination",
    title="Detailed Feedback Explorer",
    subtitle=(
        "Explore, sort, inspect, and export student feedback records controlled by the synchronized top Filter Navbar, "
        "with word-length range refinement and CSV download."
    ),
)

aspects_df = load_cleaned_aspect_data()
students_df = load_cleaned_student_data()

filter_state = render_filter_navbar(aspects_df, page_key="p06")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

view_mode = st.radio(
    "Exploration Granularity",
    [
        f"Aspect-Level Comments ({len(filtered_aspects):,} of {len(aspects_df):,} records)",
        f"Student-Level Profiles ({len(filtered_students):,} of {len(students_df):,} students)",
    ],
    horizontal=True,
)

if view_mode.startswith("Aspect-Level"):
    ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.1, 1.0])
    with ctrl1:
        min_words = int(aspects_df["word_count"].min())
        max_words = int(aspects_df["word_count"].max())
        if min_words < max_words:
            word_range = st.slider("Word Count Range", min_words, max_words, (min_words, max_words))
        else:
            word_range = (min_words, max_words)
    with ctrl2:
        sort_choice = st.selectbox(
            "Sort Records By",
            [
                "Original Excel Order",
                "Most Detailed (Longest First)",
                "Shortest First",
                "Negative First",
                "Positive First",
            ],
        )
    with ctrl3:
        max_cards = st.slider("Quote Cards to Show", 5, 60, 20, step=5)

    filtered = filtered_aspects[
        (filtered_aspects["word_count"] >= word_range[0])
        & (filtered_aspects["word_count"] <= word_range[1])
    ].copy()

    if sort_choice == "Most Detailed (Longest First)":
        filtered = filtered.sort_values(["word_count", "raw_excel_row"], ascending=[False, True])
    elif sort_choice == "Shortest First":
        filtered = filtered.sort_values(["word_count", "raw_excel_row"], ascending=[True, True])
    elif sort_choice == "Negative First":
        filtered = filtered.sort_values(["sentiment_label", "word_count"], ascending=[True, False], na_position="last")
    elif sort_choice == "Positive First":
        filtered = filtered.sort_values(["sentiment_label", "word_count"], ascending=[False, False], na_position="last")
    else:
        filtered = filtered.sort_values(["raw_excel_row", "aspect_encoded"], ascending=[True, True])

    valid_f = filtered[filtered["sentiment_label"].notna()].copy()
    sat_val = (
        f"{((valid_f['sentiment_label'].astype(int).mean() + 1.0) / 2.0) * 100:.1f}%"
        if not valid_f.empty
        else "N/A"
    )
    avg_w = f"{filtered['word_count'].mean():.1f}" if not filtered.empty else "0.0"

    render_kpi_row(
        [
            {"label": "Matching Records", "value": f"{len(filtered):,}", "delta": f"Out of {len(aspects_df):,} aspect items"},
            {"label": "Unique Students", "value": f"{filtered['student_id'].nunique():,}", "delta": "Represented in filter"},
            {"label": "Filtered Satisfaction", "value": sat_val, "delta": f"{len(valid_f)} labeled matches", "tone": "positive" if sat_val != "N/A" else "default"},
            {"label": "Mean Comment Length", "value": f"{avg_w} words", "delta": f"Max {int(filtered['word_count'].max()) if not filtered.empty else 0} words"},
        ]
    )

    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

    c_chart, c_export = st.columns([1.1, 1.4])
    with c_chart:
        st.plotly_chart(
            build_sentiment_donut(valid_f, "Sentiment Distribution (Filtered Selection)"),
            width="stretch",
            key="p06_chart_donut",
        )
    with c_export:
        with st.container(border=True, key="card_panel_p06_export"):
            st.markdown(
                """
                <div class="section-title">Export Filtered Dataset</div>
                <div class="section-caption" style="margin-bottom: 14px;">
                    Download the exact filtered subset below as UTF-8 CSV or inspect formatted quote cards and full columns.
                </div>
                """,
                unsafe_allow_html=True,
            )
            export_cols = [
                "record_id",
                "student_id",
                "raw_excel_row",
                "aspect_label",
                "sentiment_label",
                "sentiment_name",
                "clean_comment",
                "word_count",
                "detail_tier",
                "detected_themes",
                "is_label_anomaly_suspect",
                "satisfaction_segment",
            ]
            csv_bytes = filtered[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download Filtered CSV ({len(filtered)} rows)",
                data=csv_bytes,
                file_name="filtered_student_feedback.csv",
                mime="text/csv",
                width="stretch",
            )

    tab_cards, tab_table = st.tabs(["Formatted Feedback Cards", "Tabular Data View"])
    with tab_cards:
        render_feedback_cards(filtered, max_items=max_cards)
    with tab_table:
        st.dataframe(filtered[export_cols], width="stretch", hide_index=True)

else:
    st_f1, st_f2 = st.columns([1.2, 1.2])
    with st_f1:
        min_neg = st.slider("Minimum Negative Aspects per Student", 0, 6, 0)
    with st_f2:
        stu_sort = st.selectbox(
            "Sort Students By",
            ["Lowest Satisfaction First", "Highest Satisfaction First", "Most Words Written", "Original Excel Row"],
        )

    s_filt = filtered_students[filtered_students["negative_count"] >= min_neg].copy()
    if stu_sort == "Lowest Satisfaction First":
        s_filt = s_filt.sort_values(["student_satisfaction_pct", "negative_count"], ascending=[True, False])
    elif stu_sort == "Highest Satisfaction First":
        s_filt = s_filt.sort_values(["student_satisfaction_pct", "total_words"], ascending=[False, False])
    elif stu_sort == "Most Words Written":
        s_filt = s_filt.sort_values("total_words", ascending=False)
    else:
        s_filt = s_filt.sort_values("raw_excel_row", ascending=True)

    render_kpi_row(
        [
            {"label": "Matching Students", "value": f"{len(s_filt):,}", "delta": f"Out of {len(students_df):,} unique respondents"},
            {"label": "Avg Satisfaction Index", "value": f"{s_filt['student_satisfaction_pct'].mean():.1f}%" if not s_filt.empty else "N/A", "delta": "Across matching profiles"},
            {"label": "Mean Negative Aspects", "value": f"{s_filt['negative_count'].mean():.2f}" if not s_filt.empty else "0", "delta": "Per student"},
            {"label": "Mean Total Words", "value": f"{s_filt['total_words'].mean():.1f}" if not s_filt.empty else "0", "delta": "Across all 6 pillars"},
        ]
    )

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    csv_stu = s_filt.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Student Profiles CSV ({len(s_filt)} rows)",
        data=csv_stu,
        file_name="filtered_student_profiles.csv",
        mime="text/csv",
    )
    display_stu_cols = [
        "student_id",
        "raw_excel_row",
        "merged_duplicate_count",
        "student_satisfaction_pct",
        "satisfaction_segment",
        "positive_count",
        "neutral_count",
        "negative_count",
        "teaching_text",
        "coursecontent_text",
        "examination_text",
        "labwork_text",
        "library_facilities_text",
        "extracurricular_text",
    ]
    st.dataframe(s_filt[display_stu_cols], width="stretch", hide_index=True)
