"""Main entry point for the Student Feedback Analytics & Intelligence System."""

from __future__ import annotations

import streamlit as st

from utils.data_loader import (
    load_cleaned_aspect_data,
    load_cleaned_student_data,
    load_cleaning_summary,
    load_model_report,
)
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    init_page,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Home", page_icon="🎓", nav_key="home")

render_page_hero(
    eyebrow="End-to-End Analytics & NLP Platform",
    title="Student Feedback Analytics & Intelligence System",
    subtitle=(
        "A modular data engineering, exploratory analytics, and machine learning platform "
        "analyzing multi-aspect student feedback across Teaching, Course Content, Examinations, "
        "Lab Work, Library Facilities, and Extracurricular Activities."
    ),
)

try:
    students_df = load_cleaned_student_data()
    aspects_df = load_cleaned_aspect_data()
    cleaning_summary = load_cleaning_summary()
    model_report = load_model_report()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python data_cleaning.py`, `python eda_analysis.py`, and `python train_models.py` first.")
    st.stop()

filter_state = render_filter_navbar(aspects_df, page_key="home")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

valid_aspects = filtered_aspects[filtered_aspects["sentiment_label"].notna()].copy()
if valid_aspects.empty:
    pos_share = 0.0
    overall_sat_str = "N/A"
    sat_delta = "No labeled records match current filters"
    sat_tone = "default"
else:
    valid_aspects["sentiment_label"] = valid_aspects["sentiment_label"].astype(int)
    pos_share = float((valid_aspects["sentiment_label"] == 1).mean() * 100)
    overall_sat = float(((valid_aspects["sentiment_label"].mean() + 1.0) / 2.0) * 100)
    overall_sat_str = f"{overall_sat:.1f}%"
    sat_delta = f"{pos_share:.1f}% positive ratings across selection"
    sat_tone = "positive"

sent_best = model_report.get("sentiment_task", {})
cat_best = model_report.get("category_task", {})

render_kpi_row(
    [
        {
            "label": "Deduplicated Students",
            "value": f"{len(filtered_students):,}",
            "delta": f"From {cleaning_summary.get('raw_student_rows', 185)} raw submissions ({cleaning_summary.get('normalized_duplicate_rows_removed', 14)} duplicates removed)",
        },
        {
            "label": "Valid Aspect Reviews",
            "value": f"{len(valid_aspects):,}",
            "delta": f"{int(filtered_aspects['has_missing_label'].sum())} missing labels preserved transparently",
        },
        {
            "label": "Overall Satisfaction Index",
            "value": overall_sat_str,
            "delta": sat_delta,
            "tone": sat_tone,
        },
        {
            "label": "Sentiment Model Macro-F1",
            "value": f"{sent_best.get('best_cv_metrics', {}).get('macro_f1', 0):.3f}",
            "delta": f"5-Fold Grouped CV · {sent_best.get('best_model_name', 'N/A')}",
            "tone": "positive",
        },
    ]
)

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([1.35, 1])

with col_left:
    with st.container(border=True, key="card_panel_home_left"):
        st.markdown(
            """
            <div class="section-title">Analytical Modules</div>
            <div class="section-caption" style="margin-bottom: 12px;">
                Navigate across seven specialized views tailored strictly to the verified structure of the uploaded survey dataset.
            </div>
            """,
            unsafe_allow_html=True,
        )
        nav_col1, nav_col2 = st.columns(2)
        with nav_col1:
            st.page_link("pages/01_Executive_Overview.py", label="Executive Overview", icon="📊")
            st.caption("High-level KPIs, aspect rankings, sentiment share, and audit ledger.")
            st.page_link("pages/02_Teaching_and_Course_Content.py", label="Teaching & Course Content", icon="🎓")
            st.caption("Lecture delivery, punctuality, syllabus depth, and study material insights.")
            st.page_link("pages/03_Exams_Labs_and_Campus.py", label="Exams, Labs, Library & Campus", icon="🧪")
            st.caption("Operational service bottlenecks across labs, exams, library, and events.")
            st.page_link("pages/04_Cross_Aspect_Comparison.py", label="Cross-Aspect & Segments", icon="🧭")
            st.caption("Student satisfaction segments, correlation matrix, and comment-depth patterns.")
        with nav_col2:
            st.page_link("pages/05_Predictive_and_Sentiment_Analytics.py", label="Predictive & Sentiment ML", icon="🤖")
            st.caption("Live feedback classifier, grouped CV benchmarks, and confusion matrices.")
            st.page_link("pages/06_Feedback_Explorer.py", label="Detailed Feedback Explorer", icon="🔎")
            st.caption("Searchable multi-filter explorer with quote cards and CSV export.")
            st.page_link("pages/07_Story_Slideshow.py", label="Story Slideshow", icon="🎞️")
            st.caption("7-chapter guided narrative synthesis with downloadable executive brief.")

with col_right:
    with st.container(border=True, key="card_panel_home_right"):
        st.markdown(
            """
            <div class="section-title">Pipeline Architecture &amp; Scope Transparency</div>
            <div class="section-caption" style="margin-bottom: 12px;">
                Built phase-by-phase with strict separation of data engineering, training, and inference.
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_insight_card(
            "Dataset Scope Fidelity",
            "The uploaded dataset (finalDataset0.2) records 6 structured university aspects per respondent without Faculty, Department, Subject, Semester, or Timestamp columns. Every dashboard page reflects these actual 6 pillars without fabricated metadata.",
            tone="default",
        )
        render_insight_card(
            "Leakage-Free ML Serving",
            f"Models are pre-trained offline via 5-fold StratifiedGroupKFold (grouped by student_id) and cached via st.cache_resource. Category routing ({cat_best.get('best_cv_metrics', {}).get('accuracy', 0)*100:.1f}% CV acc) is scoped to descriptive comments (>=3 words).",
            tone="success",
        )
