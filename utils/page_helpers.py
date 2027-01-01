"""Shared UI components, CSS injection, sidebar branding, and aggregation helpers."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from config import ASPECT_KEYS, ASPECT_LABELS, STYLE_CSS_PATH
from utils.data_loader import load_cleaning_summary
from utils.filter_navbar import (
    STATE_CATS,
    STATE_RATINGS,
    STATE_SEARCH,
    render_top_navbar,
)


def init_page(page_title: str, page_icon: str = "📊", nav_key: str = "home") -> None:
    """Configure Streamlit page, inject CSS, render top navbar and sidebar branding."""
    st.set_page_config(
        page_title=f"{page_title} · Student Feedback Analytics",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if STYLE_CSS_PATH.exists():
        css_text = STYLE_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)

    render_top_navbar(active_key=nav_key)
    render_sidebar_branding()


def render_sidebar_branding() -> None:
    """Render custom editorial brand header, dataset ledger, and rating dictionary."""
    summary = load_cleaning_summary()
    raw_n = summary.get("raw_student_rows", 185)
    clean_n = summary.get("cleaned_student_rows", 171)
    aspect_n = summary.get("valid_labeled_aspect_records", 1021)

    cats = st.session_state.get(STATE_CATS)
    rats = st.session_state.get(STATE_RATINGS)
    search_q = st.session_state.get(STATE_SEARCH, "")
    cat_status = f"{len(cats)} / 6" if cats is not None else "6 / 6"
    rat_status = f"{len(rats)} / 4" if rats is not None else "4 / 4"

    st.sidebar.markdown(
        """
        <div class="sidebar-brand-card">
            <div class="sidebar-brand-eyebrow">Academic Intelligence</div>
            <div class="sidebar-brand-title">Student Feedback Analytics</div>
            <div class="sidebar-brand-sub">
                Multi-aspect sentiment, NLP routing, and institutional story dashboard.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-meta-box">
            <strong>Dataset Provenance</strong><br/>
            • Raw Submissions: <strong>{raw_n}</strong><br/>
            • Deduplicated Students: <strong>{clean_n}</strong><br/>
            • Labeled Aspect Items: <strong>{aspect_n}</strong><br/>
            • Missing Labels Preserved: <strong>{summary.get('missing_label_aspect_records', 5)}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-meta-box">
            <strong>Rating Scale &amp; Slicer Sync</strong><br/>
            • <strong>+1</strong> = Positive &nbsp;|&nbsp; <strong>0</strong> = Neutral &nbsp;|&nbsp; <strong>-1</strong> = Negative<br/>
            • Active Categories: <strong>{cat_status}</strong><br/>
            • Active Ratings: <strong>{rat_status}</strong><br/>
            • Search Query: <strong>{html.escape(search_q) if search_q else "None"}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render styled editorial page header banner."""
    st.markdown(
        f"""
        <div class="page-hero">
            <div class="page-hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="page-hero-title">{html.escape(title)}</h1>
            <p class="page-hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict[str, str]]) -> None:
    """Render responsive row of rounded KPI cards with subtle shadows."""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        tone = card.get("tone", "")
        delta_html = html.escape(card.get("delta", ""))
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(card['label'])}</div>
                <div class="kpi-value">{html.escape(card['value'])}</div>
                <div class="kpi-delta {tone}">{delta_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_insight_card(tag: str, body: str, tone: str = "default") -> None:
    """Render styled qualitative or analytical insight box."""
    tone_cls = tone if tone in {"success", "warning", "negative"} else ""
    st.markdown(
        f"""
        <div class="insight-card {tone_cls}">
            <div class="insight-tag">{html.escape(tag)}</div>
            <div class="insight-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


ASPECT_STATS_COLUMNS = [
    "aspect_key",
    "aspect_label",
    "valid_count",
    "missing_count",
    "positive_count",
    "neutral_count",
    "negative_count",
    "positive_pct",
    "neutral_pct",
    "negative_pct",
    "mean_polarity",
    "satisfaction_pct",
    "avg_word_count",
]


def compute_aspect_stats_table(aspect_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sentiment counts, percentages, and satisfaction index per aspect."""
    rows: list[dict[str, Any]] = []
    for key in ASPECT_KEYS:
        sub_all = aspect_df[aspect_df["aspect_key"] == key]
        sub_valid = sub_all[sub_all["sentiment_label"].notna()].copy()
        if sub_valid.empty:
            continue
        sub_valid["sentiment_label"] = sub_valid["sentiment_label"].astype(int)
        n_valid = len(sub_valid)
        pos = int((sub_valid["sentiment_label"] == 1).sum())
        neu = int((sub_valid["sentiment_label"] == 0).sum())
        neg = int((sub_valid["sentiment_label"] == -1).sum())
        mean_pol = float(sub_valid["sentiment_label"].mean())
        sat_pct = ((mean_pol + 1.0) / 2.0) * 100.0
        rows.append(
            {
                "aspect_key": key,
                "aspect_label": ASPECT_LABELS[key],
                "valid_count": n_valid,
                "missing_count": int(sub_all["has_missing_label"].sum()),
                "positive_count": pos,
                "neutral_count": neu,
                "negative_count": neg,
                "positive_pct": round(pos / n_valid * 100.0, 2),
                "neutral_pct": round(neu / n_valid * 100.0, 2),
                "negative_pct": round(neg / n_valid * 100.0, 2),
                "mean_polarity": round(mean_pol, 4),
                "satisfaction_pct": round(sat_pct, 2),
                "avg_word_count": round(float(sub_all["word_count"].mean()), 2),
            }
        )
    return pd.DataFrame(rows, columns=ASPECT_STATS_COLUMNS)


def render_feedback_cards(df: pd.DataFrame, max_items: int = 25) -> None:
    """Render styled student comment quote cards with responsive flex metadata."""
    if df.empty:
        st.info("No feedback comments match the selected filters.")
        return

    badge_cls_map = {
        "Positive": "badge-positive",
        "Neutral": "badge-neutral",
        "Negative": "badge-negative",
        "Unlabeled": "badge-unlabeled",
    }

    for _, row in df.head(max_items).iterrows():
        s_name = str(row["sentiment_name"])
        badge_cls = badge_cls_map.get(s_name, "badge-unlabeled")
        anom_html = (
            '<span class="badge-pill badge-negative">Label Review Flag</span>'
            if bool(row.get("is_label_anomaly_suspect", False))
            else ""
        )
        comment_html = html.escape(str(row["clean_comment"]))
        aspect_html = html.escape(str(row["aspect_label"]))
        student_html = html.escape(str(row["student_id"]))
        themes_html = html.escape(str(row.get("detected_themes", "")))
        words = int(row.get("word_count", 0))

        st.markdown(
            f"""
            <div class="feedback-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
                    <div>
                        <span class="badge-pill {badge_cls}">{html.escape(s_name)}</span>
                        <span class="badge-pill badge-aspect">{aspect_html}</span>
                        {anom_html}
                    </div>
                    <span style="font-size:0.78rem; color:#7A6A58;">
                        {student_html} · Excel Row {int(row['raw_excel_row'])} · {words} words
                    </span>
                </div>
                <div style="font-size:0.94rem; color:#493A2B; line-height:1.5; margin-bottom:6px;">
                    “{comment_html}”
                </div>
                <div style="font-size:0.77rem; color:#7A6A58;">
                    <strong>Themes:</strong> {themes_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
