"""Page 7: Interactive Story Slideshow (Last item in Top Navigation Navbar)."""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from config import THEME
from utils.charts import (
    apply_chart_theme,
    build_aspect_stacked_bar,
    build_confusion_matrix_plotly,
    build_satisfaction_lollipop_or_bar,
    build_sentiment_donut,
    build_student_segment_chart,
    build_theme_breakdown_bar,
    build_word_count_distribution,
    empty_chart_notice,
)
from utils.data_loader import (
    load_cleaned_aspect_data,
    load_cleaned_student_data,
    load_cleaning_summary,
    load_eda_summary,
    load_model_report,
)
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    compute_aspect_stats_table,
    init_page,
    render_feedback_cards,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Story Slideshow", page_icon="🎞️", nav_key="p07")

render_page_hero(
    eyebrow="Page 07 · Guided Data Storytelling",
    title="Interactive Analytics Story Slideshow",
    subtitle=(
        "A 7-chapter narrative walkthrough synthesized directly from the cleaned dataset, "
        "exploratory analysis, recurring student themes, and leakage-free machine learning benchmarks."
    ),
)

aspects_df = load_cleaned_aspect_data()
students_df = load_cleaned_student_data()
cleaning_summary = load_cleaning_summary()
eda_summary = load_eda_summary()
model_report = load_model_report()

filter_state = render_filter_navbar(aspects_df, page_key="p07")
filtered_aspects, filtered_students = apply_navbar_filters(aspects_df, students_df, filter_state)

SLIDES = [
    {"id": 0, "short": "1 · Scope", "title": "Chapter 1: Auditing the Survey Foundation", "subtitle": "From 185 raw submissions to 171 deduplicated student profiles across 6 institutional pillars."},
    {"id": 1, "short": "2 · Pillars", "title": "Chapter 2: The Institutional Scorecard", "subtitle": "Comparing satisfaction and complaint concentration across all six university dimensions."},
    {"id": 2, "short": "3 · Depth", "title": "Chapter 3: Why Dissatisfaction Drives Detail", "subtitle": "Quantifying how negative and neutral reviews carry ~5× higher median word counts than praise."},
    {"id": 3, "short": "4 · Core", "title": "Chapter 4: Teaching Punctuality vs. Content Depth", "subtitle": "Why Teaching records the highest neutrality (19.9%) and Course Content needs practical depth."},
    {"id": 4, "short": "5 · Ops", "title": "Chapter 5: Lab, Library & Exam Pain Points", "subtitle": "Pinpointing specific operational bottlenecks driving negative student sentiment."},
    {"id": 5, "short": "6 · ML", "title": "Chapter 6: Leakage-Free NLP & Sentiment Models", "subtitle": "Evaluating grouped cross-validation performance for sentiment scoring and aspect routing."},
    {"id": 6, "short": "7 · Plan", "title": "Chapter 7: Evidence-Backed Institutional Roadmap", "subtitle": "Prioritized interventions grounded directly in observed negative concentration and student voices."},
]

STATE_SLIDE = "_story_slide_index"
if STATE_SLIDE not in st.session_state:
    st.session_state[STATE_SLIDE] = 0


def _go_prev() -> None:
    st.session_state[STATE_SLIDE] = max(0, int(st.session_state[STATE_SLIDE]) - 1)


def _go_next() -> None:
    st.session_state[STATE_SLIDE] = min(len(SLIDES) - 1, int(st.session_state[STATE_SLIDE]) + 1)


def _go_to(idx: int) -> None:
    st.session_state[STATE_SLIDE] = idx


# Clean 2-row Slideshow controller (no nested columns squeezing button labels)
cur_idx = int(st.session_state[STATE_SLIDE])
ctrl_cols = st.columns([1.0, 3.6, 1.0], vertical_alignment="center")

with ctrl_cols[0]:
    st.button(
        "◀ Previous",
        key="story_prev_btn",
        on_click=_go_prev,
        disabled=cur_idx == 0,
        width="stretch",
    )

with ctrl_cols[1]:
    st.markdown(
        f"<div style='text-align:center; font-size:0.86rem; font-weight:700; color:#493A2B; margin-bottom:4px;'>"
        f"Chapter {cur_idx + 1} of {len(SLIDES)} · {html.escape(SLIDES[cur_idx]['short'])}</div>",
        unsafe_allow_html=True,
    )
    st.progress((cur_idx + 1) / len(SLIDES))

with ctrl_cols[2]:
    st.button(
        "Next ▶",
        key="story_next_btn",
        on_click=_go_next,
        disabled=cur_idx == len(SLIDES) - 1,
        width="stretch",
    )

with st.container(key="story_pill_row"):
    pill_cols = st.columns(len(SLIDES), gap="small")
    for idx, s in enumerate(SLIDES):
        with pill_cols[idx]:
            st.button(
                s["short"],
                key=f"story_jump_{idx}",
                on_click=_go_to,
                args=(idx,),
                type="primary" if idx == cur_idx else "secondary",
                width="stretch",
            )

slide_meta = SLIDES[cur_idx]
st.markdown(
    f"""
    <div class="story-slide-banner">
        <div class="story-step-pill">Slide {cur_idx + 1} of {len(SLIDES)}</div>
        <h2 style="margin:0 0 6px 0; color:#493A2B; font-family:'Playfair Display', Georgia, serif;">
            {html.escape(slide_meta['title'])}
        </h2>
        <p style="margin:0; color:#7A6A58; font-size:0.95rem;">
            {html.escape(slide_meta['subtitle'])}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

valid_df = filtered_aspects[filtered_aspects["sentiment_label"].notna()].copy()
if not valid_df.empty:
    valid_df["sentiment_label"] = valid_df["sentiment_label"].astype(int)
aspect_stats = compute_aspect_stats_table(filtered_aspects)


def _render_slide_1() -> None:
    pos_pct = (valid_df["sentiment_label"] == 1).mean() * 100 if not valid_df.empty else 0.0
    sat_pct = ((valid_df["sentiment_label"].mean() + 1.0) / 2.0) * 100 if not valid_df.empty else 0.0
    render_kpi_row(
        [
            {"label": "Raw Excel Submissions", "value": f"{cleaning_summary.get('raw_student_rows', 185)}", "delta": "finalDataset0.2 (12 paired columns)"},
            {"label": "Unique Cleaned Students", "value": f"{len(filtered_students)}", "delta": f"{cleaning_summary.get('normalized_duplicate_rows_removed', 14)} duplicates merged cleanly"},
            {"label": "Labeled Aspect Reviews", "value": f"{len(valid_df)}", "delta": f"{int(filtered_aspects['has_missing_label'].sum())} unlabeled · {int(filtered_aspects['is_label_anomaly_suspect'].sum())} anomaly flags"},
            {"label": "Overall Satisfaction Index", "value": f"{sat_pct:.1f}%", "delta": f"{pos_pct:.1f}% positive polarity", "tone": "positive" if not valid_df.empty else "default"},
        ]
    )
    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.plotly_chart(
            build_sentiment_donut(valid_df, f"Overall Sentiment Balance (n = {len(valid_df)})"),
            width="stretch",
            key="p07_s1_donut",
        )
    with c2:
        st.plotly_chart(
            build_student_segment_chart(filtered_students, "Student Respondent Segments"),
            width="stretch",
            key="p07_s1_segments",
        )
    render_insight_card(
        "Audit & Integrity Takeaway",
        "Preserving the 5 missing polarity cells as explicit nulls and flagging 4 label-text mismatches rather than inventing ground truth ensures all downstream analytics and ML benchmarks remain verifiable.",
        tone="default",
    )


def _render_slide_2() -> None:
    if aspect_stats.empty:
        st.info("No labeled records match the current filter selection.")
        return
    best = aspect_stats.sort_values("satisfaction_pct", ascending=False).iloc[0]
    worst = aspect_stats.sort_values("negative_pct", ascending=False).iloc[0]
    render_kpi_row(
        [
            {"label": "Top Rated Pillar", "value": str(best["aspect_label"]), "delta": f"{best['satisfaction_pct']:.1f}% satisfaction", "tone": "positive"},
            {"label": "Highest Friction Pillar", "value": str(worst["aspect_label"]), "delta": f"{worst['negative_pct']:.1f}% negative ({int(worst['negative_count'])})", "tone": "negative"},
            {"label": "Pillars Evaluated", "value": f"{len(aspect_stats)}", "delta": "Across active selection"},
            {"label": "Satisfaction Spread", "value": f"{best['satisfaction_pct'] - worst['satisfaction_pct']:.1f} pts", "delta": "Gap between top and bottom aspect"},
        ]
    )
    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_aspect_stacked_bar(aspect_stats, "Sentiment Composition Across Pillars"),
            width="stretch",
            key="p07_s2_stacked",
        )
    with c2:
        st.plotly_chart(
            build_satisfaction_lollipop_or_bar(aspect_stats, metric_col="satisfaction_pct", title="Satisfaction Index Ranking (0–100%)"),
            width="stretch",
            key="p07_s2_rank",
        )


def _render_slide_3() -> None:
    if valid_df.empty:
        st.info("No labeled records match the current filter selection.")
        return
    pos_med = valid_df.loc[valid_df["sentiment_name"] == "Positive", "word_count"].median()
    neu_med = valid_df.loc[valid_df["sentiment_name"] == "Neutral", "word_count"].median()
    neg_med = valid_df.loc[valid_df["sentiment_name"] == "Negative", "word_count"].median()
    single_pos = valid_df[valid_df["detail_tier"] == "Single-Word"]
    single_pos_pct = (single_pos["sentiment_name"] == "Positive").mean() * 100 if not single_pos.empty else 0.0
    render_kpi_row(
        [
            {"label": "Positive Median Length", "value": f"{pos_med:.0f} words" if pd.notna(pos_med) else "—", "delta": "Mostly brief praise ('Good', 'Excellent')", "tone": "positive"},
            {"label": "Neutral Median Length", "value": f"{neu_med:.0f} words" if pd.notna(neu_med) else "—", "delta": "Balanced 'good... but...' critiques", "tone": "warning"},
            {"label": "Negative Median Length", "value": f"{neg_med:.0f} words" if pd.notna(neg_med) else "—", "delta": "Specific operational grievances", "tone": "negative"},
            {"label": "Single-Word Positive Rate", "value": f"{single_pos_pct:.1f}%", "delta": f"{len(single_pos)} single-word entries"},
        ]
    )
    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.plotly_chart(
            build_word_count_distribution(valid_df, "Words per Comment by Sentiment Polarity"),
            width="stretch",
            key="p07_s3_words",
        )
    with c2:
        st.markdown("#### Longest Qualitative Student Voices")
        top_detailed = valid_df.sort_values("word_count", ascending=False)
        render_feedback_cards(top_detailed, max_items=3)


def _render_slide_4() -> None:
    acad = filtered_aspects[filtered_aspects["aspect_key"].isin(["teaching", "coursecontent"])].copy()
    if acad.empty:
        st.info("No Teaching or Course Content records match the current filter selection.")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_theme_breakdown_bar(acad[acad["aspect_key"] == "teaching"], title="Teaching Themes (Punctuality vs. Interaction)", top_n=6),
            width="stretch",
            key="p07_s4_teach",
        )
    with c2:
        st.plotly_chart(
            build_theme_breakdown_bar(acad[acad["aspect_key"] == "coursecontent"], title="Course Content Themes (Depth & Materials)", top_n=6),
            width="stretch",
            key="p07_s4_content",
        )
    ic1, ic2 = st.columns(2)
    with ic1:
        render_insight_card(
            "Teaching Insight",
            "Teaching has only 7.6% negative feedback overall, yet 19.9% neutral responses—students frequently praise faculty punctuality while requesting better two-way interaction and slower lecture pacing.",
            tone="warning",
        )
    with ic2:
        render_insight_card(
            "Course Content Insight",
            "Negative course content comments (16.5%) consistently ask for practical industry depth (e.g., Linux, GitHub, real-world coding) and timely study-material/PPT uploads rather than slide-heavy rote coverage.",
            tone="negative",
        )


def _render_slide_5() -> None:
    ops = filtered_aspects[filtered_aspects["aspect_key"].isin(["labwork", "library_facilities", "examination", "extracurricular"])].copy()
    if ops.empty:
        st.info("No operational service records match the current filter selection.")
        return
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.plotly_chart(
            build_theme_breakdown_bar(ops, title="Top Operational Themes Across Labs, Library, Exams & Events", top_n=10),
            width="stretch",
            key="p07_s5_themes",
        )
    with c2:
        st.markdown("#### Critical Operational Voices")
        crit = ops[ops["sentiment_name"] == "Negative"].sort_values("word_count", ascending=False)
        render_feedback_cards(crit if not crit.empty else ops, max_items=3)


def _render_slide_6() -> None:
    sent_t = model_report.get("sentiment_task", {})
    cat_t = model_report.get("category_task", {})
    sent_cv = sent_t.get("best_cv_metrics", {})
    cat_cv = cat_t.get("best_cv_metrics", {})
    dedup_cv = sent_t.get("unique_phrasing_audit", {}).get("cv_metrics", {})
    render_kpi_row(
        [
            {"label": "Sentiment CV Accuracy", "value": f"{sent_cv.get('accuracy', 0)*100:.1f}%", "delta": f"Macro-F1 {sent_cv.get('macro_f1', 0):.3f} ({sent_t.get('best_model_name', '')})", "tone": "positive"},
            {"label": "Unique-Text Audit", "value": f"{dedup_cv.get('macro_f1', 0):.3f} F1", "delta": f"Acc {dedup_cv.get('accuracy', 0)*100:.1f}% on n=589 unique phrasings"},
            {"label": "6-Class Aspect Router", "value": f"{cat_cv.get('accuracy', 0)*100:.1f}%", "delta": f"Macro-F1 {cat_cv.get('macro_f1', 0):.3f} (comments >= 3 words)", "tone": "positive"},
            {"label": "Validation Strategy", "value": "5-Fold Grouped", "delta": "StratifiedGroupKFold by student_id"},
        ]
    )
    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_confusion_matrix_plotly(
                sent_cv.get("confusion_matrix", []),
                sent_cv.get("labels", []),
                "Sentiment Classifier Out-of-Fold Confusion Matrix",
            ),
            width="stretch",
            key="p07_s6_cm_sent",
        )
    with c2:
        st.plotly_chart(
            build_confusion_matrix_plotly(
                cat_cv.get("confusion_matrix", []),
                cat_cv.get("labels", []),
                "Category Router Out-of-Fold Confusion Matrix",
            ),
            width="stretch",
            key="p07_s6_cm_cat",
        )


def _render_slide_7() -> None:
    roadmap = [
        ("Priority 1 · Lab Work (21.6% Negative)", "Audit lab PC/instrument availability, break 3-hour sessions into focused 2-hour practicals with live project work, and standardize CA/viva evaluation rubrics.", "negative"),
        ("Priority 2 · Library Facilities (17.3% Negative)", "Increase specimen copies of high-demand core textbooks, extend standard loan duration from 1 to 2 weeks, and clarify library rule/fine communication.", "warning"),
        ("Priority 3 · Course Content & Teaching (16.5% / 7.6% Neg)", "Mandate timely PPT/notes uploads, shift syllabi toward conceptual & industry-aligned practice, and coach faculty on interactive pacing beyond slide reading.", "warning"),
        ("Priority 4 · Examinations & Extracurricular (14.1% / 7.0% Neg)", "Share post-exam MCQ/OMR answer keys for transparent scrutiny, balance exam duration, and grant structured attendance grace so day scholars can participate in major events.", "success"),
    ]
    for title_r, desc_r, tone_r in roadmap:
        render_insight_card(title_r, desc_r, tone=tone_r)

    brief_md = (
        "# Student Feedback Analytics — Executive Story Brief\n\n"
        f"- **Dataset Scope:** {cleaning_summary.get('raw_student_rows', 185)} raw rows -> {cleaning_summary.get('cleaned_student_rows', 171)} unique students ({cleaning_summary.get('valid_labeled_aspect_records', 1021)} labeled aspect items)\n"
        f"- **Overall Satisfaction Index:** {eda_summary.get('overall_metrics', {}).get('overall_satisfaction_pct', 78.75):.2f}% "
        f"({eda_summary.get('overall_metrics', {}).get('positive_pct', 71.5)}% Positive, "
        f"{eda_summary.get('overall_metrics', {}).get('neutral_pct', 14.5)}% Neutral, "
        f"{eda_summary.get('overall_metrics', {}).get('negative_pct', 14.01)}% Negative)\n"
        f"- **Sentiment Classifier (5-Fold Student-Grouped CV):** {model_report.get('sentiment_task', {}).get('best_model_name', '')} · "
        f"Acc {model_report.get('sentiment_task', {}).get('best_cv_metrics', {}).get('accuracy', 0)*100:.2f}%, "
        f"Macro-F1 {model_report.get('sentiment_task', {}).get('best_cv_metrics', {}).get('macro_f1', 0):.4f}\n\n"
        "## Action Roadmap\n"
        + "\n".join(f"- **{t}:** {d}" for t, d, _ in roadmap)
        + "\n"
    )
    st.download_button(
        "Download Executive Story Brief (.md)",
        data=brief_md.encode("utf-8"),
        file_name="student_feedback_story_brief.md",
        mime="text/markdown",
    )


RENDERERS = [
    _render_slide_1,
    _render_slide_2,
    _render_slide_3,
    _render_slide_4,
    _render_slide_5,
    _render_slide_6,
    _render_slide_7,
]

RENDERERS[cur_idx]()
