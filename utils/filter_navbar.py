"""Persistent Top Navigation Bar & Synchronized Multi-Filter Toolbar."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from config import ASPECT_KEYS, ASPECT_LABELS, SENTIMENT_MAP

NAVBAR_CATEGORY_LABELS: dict[str, str] = {
    "teaching": "Teaching",
    "coursecontent": "Course Content",
    "examination": "Examination",
    "labwork": "Lab Work",
    "library_facilities": "Library Facilities",
    "extracurricular": "Extracurricular Activities",
}

UNLABELED_KEY = "UNLABELED"

NAVBAR_RATING_LABELS: dict[Any, str] = {
    -1: "-1 (Negative)",
    0: "0 (Neutral)",
    1: "1 (Positive)",
    UNLABELED_KEY: "Unlabeled (Missing)",
}

DETAIL_TIER_ORDER = [
    "Single-Word",
    "Brief (2-5 words)",
    "Detailed (6-20 words)",
    "In-Depth (21+ words)",
]

SEGMENT_ORDER = [
    "All-Positive",
    "Generally Satisfied",
    "Mixed Experience",
    "Dissatisfied / At-Risk",
]

# Canonical non-widget session-state keys (persist across Streamlit page navigation)
STATE_CATS = "_navbar_selected_categories"
STATE_RATINGS = "_navbar_selected_ratings"
STATE_TIERS = "_navbar_selected_tiers"
STATE_SEGMENTS = "_navbar_selected_segments"
STATE_THEMES = "_navbar_selected_themes"
STATE_SEARCH = "_navbar_search_query"
STATE_DESC_ONLY = "_navbar_descriptive_only"
STATE_ANOM_ONLY = "_navbar_anomalies_only"

NAV_ITEMS = [
    {"key": "home", "page": "app.py", "label": "Home", "icon": "🏠"},
    {"key": "p01", "page": "pages/01_Executive_Overview.py", "label": "Overview", "icon": "📊"},
    {"key": "p02", "page": "pages/02_Teaching_and_Course_Content.py", "label": "Teaching", "icon": "🎓"},
    {"key": "p03", "page": "pages/03_Exams_Labs_and_Campus.py", "label": "Campus Ops", "icon": "🧪"},
    {"key": "p04", "page": "pages/04_Cross_Aspect_Comparison.py", "label": "Segments", "icon": "🧭"},
    {"key": "p05", "page": "pages/05_Predictive_and_Sentiment_Analytics.py", "label": "Predictive ML", "icon": "🤖"},
    {"key": "p06", "page": "pages/06_Feedback_Explorer.py", "label": "Explorer", "icon": "🔎"},
    {"key": "p07", "page": "pages/07_Story_Slideshow.py", "label": "Story Slideshow", "icon": "🎞️"},
]


def render_top_navbar(active_key: str) -> None:
    """Render the unified top horizontal page navigation bar with Story Slideshow last."""
    col_weights = [0.85, 0.98, 0.95, 1.18, 0.98, 1.25, 0.92, 1.48]
    with st.container(border=True, key="top_nav_shell"):
        cols = st.columns(col_weights, gap="small", vertical_alignment="center")
        for col, item in zip(cols, NAV_ITEMS):
            is_active = item["key"] == active_key
            pill_key = f"nav_pill_{item['key']}_{'active' if is_active else 'idle'}"
            with col:
                with st.container(key=pill_key):
                    try:
                        st.page_link(
                            item["page"],
                            label=item["label"],
                            icon=item["icon"],
                            width="stretch",
                        )
                    except st.errors.StreamlitPageNotFoundError:
                        # Standalone subpage test fallback when entrypoint is not app.py
                        badge_bg = "#9B7653" if is_active else "transparent"
                        badge_fg = "#FFFDF8" if is_active else "#493A2B"
                        st.markdown(
                            f"<div style='text-align:center;padding:6px 8px;border-radius:10px;"
                            f"background:{badge_bg};color:{badge_fg};font-size:0.82rem;font-weight:600;'>"
                            f"{item['icon']} {html.escape(item['label'])}</div>",
                            unsafe_allow_html=True,
                        )


def _extract_available_options(aspects_df: pd.DataFrame) -> dict[str, list[Any]]:
    """Derive all filter options dynamically from the loaded dataset."""
    present_cats = set(aspects_df["aspect_key"].dropna().astype(str).unique())
    cat_keys = [k for k in ASPECT_KEYS if k in present_cats]
    for extra in sorted(present_cats - set(cat_keys)):
        cat_keys.append(extra)

    rating_vals: list[Any] = sorted(
        {int(v) for v in aspects_df["sentiment_label"].dropna().astype(int).unique()}
    )
    if aspects_df["has_missing_label"].fillna(False).any():
        rating_vals.append(UNLABELED_KEY)

    present_tiers = set(aspects_df["detail_tier"].dropna().astype(str).unique())
    tier_vals = [t for t in DETAIL_TIER_ORDER if t in present_tiers]
    for extra in sorted(present_tiers - set(tier_vals)):
        tier_vals.append(extra)

    present_segs = set(aspects_df["satisfaction_segment"].dropna().astype(str).unique())
    seg_vals = [s for s in SEGMENT_ORDER if s in present_segs]
    for extra in sorted(present_segs - set(seg_vals)):
        seg_vals.append(extra)

    theme_vals = sorted(
        {
            t.strip()
            for raw in aspects_df["detected_themes"].dropna().astype(str)
            for t in raw.split(" | ")
            if t.strip()
        }
    )

    return {
        "cats": cat_keys,
        "ratings": rating_vals,
        "tiers": tier_vals,
        "segments": seg_vals,
        "themes": theme_vals,
    }


def init_navbar_state(aspects_df: pd.DataFrame) -> dict[str, list[Any]]:
    """Initialize canonical session-state filter values once across all pages."""
    avail = _extract_available_options(aspects_df)

    state_map = [
        (STATE_CATS, avail["cats"]),
        (STATE_RATINGS, avail["ratings"]),
        (STATE_TIERS, avail["tiers"]),
        (STATE_SEGMENTS, avail["segments"]),
        (STATE_THEMES, avail["themes"]),
    ]
    for state_key, all_opts in state_map:
        if state_key not in st.session_state:
            st.session_state[state_key] = list(all_opts)
        else:
            st.session_state[state_key] = [v for v in st.session_state[state_key] if v in all_opts]

    if STATE_SEARCH not in st.session_state:
        st.session_state[STATE_SEARCH] = ""
    if STATE_DESC_ONLY not in st.session_state:
        st.session_state[STATE_DESC_ONLY] = False
    if STATE_ANOM_ONLY not in st.session_state:
        st.session_state[STATE_ANOM_ONLY] = False

    return avail


def _sync_group_widgets(page_key: str, group_id: str, state_key: str, options: list[Any]) -> None:
    """Sync canonical multi-select state into page-scoped widget keys."""
    selected_set = set(st.session_state[state_key])
    st.session_state[f"{page_key}_{group_id}_all"] = len(selected_set) == len(options) and len(options) > 0
    for idx, opt in enumerate(options):
        st.session_state[f"{page_key}_{group_id}_{idx}"] = opt in selected_set


def _sync_all_widgets(page_key: str, avail: dict[str, list[Any]]) -> None:
    """Synchronize all filter widget keys on the current page from canonical state."""
    _sync_group_widgets(page_key, "cat", STATE_CATS, avail["cats"])
    _sync_group_widgets(page_key, "rat", STATE_RATINGS, avail["ratings"])
    _sync_group_widgets(page_key, "tier", STATE_TIERS, avail["tiers"])
    _sync_group_widgets(page_key, "seg", STATE_SEGMENTS, avail["segments"])
    _sync_group_widgets(page_key, "thm", STATE_THEMES, avail["themes"])
    st.session_state[f"{page_key}_search_box"] = st.session_state[STATE_SEARCH]
    st.session_state[f"{page_key}_desc_only"] = bool(st.session_state[STATE_DESC_ONLY])
    st.session_state[f"{page_key}_anom_only"] = bool(st.session_state[STATE_ANOM_ONLY])


def _cb_group_select_all(page_key: str, group_id: str, state_key: str, options: list[Any]) -> None:
    checked = bool(st.session_state.get(f"{page_key}_{group_id}_all", False))
    st.session_state[state_key] = list(options) if checked else []
    _sync_group_widgets(page_key, group_id, state_key, options)


def _cb_group_clear(page_key: str, group_id: str, state_key: str, options: list[Any]) -> None:
    st.session_state[state_key] = []
    _sync_group_widgets(page_key, group_id, state_key, options)


def _cb_group_item(page_key: str, group_id: str, state_key: str, options: list[Any]) -> None:
    current = [
        opt for idx, opt in enumerate(options)
        if st.session_state.get(f"{page_key}_{group_id}_{idx}", False)
    ]
    st.session_state[state_key] = current
    st.session_state[f"{page_key}_{group_id}_all"] = len(current) == len(options) and len(options) > 0


def _cb_simple_flag(widget_key: str, state_key: str) -> None:
    st.session_state[state_key] = bool(st.session_state.get(widget_key, False))


def _cb_search_change(page_key: str) -> None:
    st.session_state[STATE_SEARCH] = str(st.session_state.get(f"{page_key}_search_box", ""))


def reset_navbar_filters(avail: dict[str, list[Any]], page_key: str | None = None) -> None:
    """Reset all filter controls back to unfiltered defaults."""
    st.session_state[STATE_CATS] = list(avail["cats"])
    st.session_state[STATE_RATINGS] = list(avail["ratings"])
    st.session_state[STATE_TIERS] = list(avail["tiers"])
    st.session_state[STATE_SEGMENTS] = list(avail["segments"])
    st.session_state[STATE_THEMES] = list(avail["themes"])
    st.session_state[STATE_SEARCH] = ""
    st.session_state[STATE_DESC_ONLY] = False
    st.session_state[STATE_ANOM_ONLY] = False
    if page_key:
        _sync_all_widgets(page_key, avail)


def _format_popover_label(
    prefix: str,
    selected: list[Any],
    options: list[Any],
    label_map: dict[Any, str] | None = None,
) -> str:
    if len(selected) == len(options):
        return f"{prefix}: All ({len(options)})"
    if len(selected) == 0:
        return f"{prefix}: None"
    if len(selected) == 1:
        val = selected[0]
        text = label_map.get(val, str(val)) if label_map else str(val)
        if len(text) > 13:
            text = text[:11] + "…"
        return f"{prefix}: {text}"
    return f"{prefix}: {len(selected)} sel."


def _render_checkbox_popover(
    *,
    page_key: str,
    group_id: str,
    state_key: str,
    prefix: str,
    options: list[Any],
    label_map: dict[Any, str] | None = None,
) -> None:
    """Render a reusable Power BI-style checkbox dropdown popover with Select All & Clear."""
    btn_label = _format_popover_label(prefix, st.session_state[state_key], options, label_map)
    with st.popover(btn_label, width="stretch"):
        h_col1, h_col2 = st.columns([0.95, 1.15], vertical_alignment="center")
        with h_col1:
            st.checkbox(
                "Select All",
                key=f"{page_key}_{group_id}_all",
                on_change=_cb_group_select_all,
                args=(page_key, group_id, state_key, options),
            )
        with h_col2:
            st.button(
                "Clear Selection",
                key=f"{page_key}_{group_id}_clear",
                on_click=_cb_group_clear,
                args=(page_key, group_id, state_key, options),
                width="stretch",
            )
        st.divider()
        for idx, opt in enumerate(options):
            label = label_map.get(opt, str(opt)) if label_map else str(opt)
            st.checkbox(
                label,
                key=f"{page_key}_{group_id}_{idx}",
                on_change=_cb_group_item,
                args=(page_key, group_id, state_key, options),
            )


def render_filter_navbar(aspects_df: pd.DataFrame, page_key: str) -> dict[str, Any]:
    """Render synchronized multi-filter bar below page header and return active state."""
    avail = init_navbar_state(aspects_df)
    _sync_all_widgets(page_key, avail)

    cats = st.session_state[STATE_CATS]
    ratings = st.session_state[STATE_RATINGS]
    tiers = st.session_state[STATE_TIERS]
    segments = st.session_state[STATE_SEGMENTS]
    themes = st.session_state[STATE_THEMES]
    search_q = str(st.session_state[STATE_SEARCH])
    desc_only = bool(st.session_state[STATE_DESC_ONLY])
    anom_only = bool(st.session_state[STATE_ANOM_ONLY])

    is_cat_filtered = len(cats) < len(avail["cats"])
    is_rat_filtered = len(ratings) < len(avail["ratings"])
    is_tier_filtered = len(tiers) < len(avail["tiers"])
    is_seg_filtered = len(segments) < len(avail["segments"])
    is_theme_filtered = len(themes) < len(avail["themes"])
    is_search_active = bool(search_q.strip())
    is_active = (
        is_cat_filtered
        or is_rat_filtered
        or is_tier_filtered
        or is_seg_filtered
        or is_theme_filtered
        or is_search_active
        or desc_only
        or anom_only
    )

    cat_label_map = {k: NAVBAR_CATEGORY_LABELS.get(k, ASPECT_LABELS.get(k, k)) for k in avail["cats"]}
    rat_label_map = {r: NAVBAR_RATING_LABELS.get(r, SENTIMENT_MAP.get(r, str(r))) for r in avail["ratings"]}

    with st.container(border=True, key="filter_navbar_shell"):
        # Row 1: Five checkbox dropdown popovers
        r1 = st.columns([1.1, 1.05, 1.05, 1.05, 1.15], gap="small", vertical_alignment="center")
        with r1[0]:
            _render_checkbox_popover(
                page_key=page_key,
                group_id="cat",
                state_key=STATE_CATS,
                prefix="Category",
                options=avail["cats"],
                label_map=cat_label_map,
            )
        with r1[1]:
            _render_checkbox_popover(
                page_key=page_key,
                group_id="rat",
                state_key=STATE_RATINGS,
                prefix="Rating",
                options=avail["ratings"],
                label_map=rat_label_map,
            )
        with r1[2]:
            _render_checkbox_popover(
                page_key=page_key,
                group_id="tier",
                state_key=STATE_TIERS,
                prefix="Depth",
                options=avail["tiers"],
            )
        with r1[3]:
            _render_checkbox_popover(
                page_key=page_key,
                group_id="seg",
                state_key=STATE_SEGMENTS,
                prefix="Segment",
                options=avail["segments"],
            )
        with r1[4]:
            _render_checkbox_popover(
                page_key=page_key,
                group_id="thm",
                state_key=STATE_THEMES,
                prefix="Theme",
                options=avail["themes"],
            )

        # Row 2: Search input + inline checkboxes + Reset button
        r2 = st.columns([2.0, 1.05, 1.0, 0.85], gap="small", vertical_alignment="center")
        with r2[0]:
            st.text_input(
                "Feedback Search",
                key=f"{page_key}_search_box",
                placeholder="🔍 Search written feedback (e.g. lab, books, checking, punctual)...",
                label_visibility="collapsed",
                on_change=_cb_search_change,
                args=(page_key,),
            )
        with r2[1]:
            st.checkbox(
                "Descriptive only",
                key=f"{page_key}_desc_only",
                help="Exclude short generic replies such as 'Good', 'Ok', or 'Average'",
                on_change=_cb_simple_flag,
                args=(f"{page_key}_desc_only", STATE_DESC_ONLY),
            )
        with r2[2]:
            st.checkbox(
                "Anomalies only",
                key=f"{page_key}_anom_only",
                help="Show only entries flagged for raw label-text contradictions",
                on_change=_cb_simple_flag,
                args=(f"{page_key}_anom_only", STATE_ANOM_ONLY),
            )
        with r2[3]:
            st.button(
                "Reset ↺",
                key=f"{page_key}_reset_btn",
                on_click=reset_navbar_filters,
                args=(avail, page_key),
                disabled=not is_active,
                width="stretch",
                help="Reset all navbar filters",
            )

        if is_active:
            pills: list[str] = []
            if is_cat_filtered:
                c_txt = ", ".join(cat_label_map.get(k, k) for k in cats) if cats else "None"
                pills.append(f"<span class='nav-filter-pill'>Category: {html.escape(c_txt)}</span>")
            if is_rat_filtered:
                r_txt = ", ".join(rat_label_map.get(r, str(r)) for r in ratings) if ratings else "None"
                pills.append(f"<span class='nav-filter-pill'>Rating: {html.escape(r_txt)}</span>")
            if is_tier_filtered:
                t_txt = ", ".join(tiers) if tiers else "None"
                pills.append(f"<span class='nav-filter-pill'>Depth: {html.escape(t_txt)}</span>")
            if is_seg_filtered:
                s_txt = ", ".join(segments) if segments else "None"
                pills.append(f"<span class='nav-filter-pill'>Segment: {html.escape(s_txt)}</span>")
            if is_theme_filtered:
                th_txt = f"{len(themes)} themes" if len(themes) > 2 else (", ".join(themes) if themes else "None")
                pills.append(f"<span class='nav-filter-pill'>Theme: {html.escape(th_txt)}</span>")
            if is_search_active:
                pills.append(f"<span class='nav-filter-pill'>Search: “{html.escape(search_q.strip())}”</span>")
            if desc_only:
                pills.append("<span class='nav-filter-pill'>Descriptive Comments Only</span>")
            if anom_only:
                pills.append("<span class='nav-filter-pill'>Flagged Anomalies Only</span>")

            st.markdown(
                "<div class='nav-active-strip'>"
                "<span class='nav-active-label'>Active Filters:</span> "
                + " ".join(pills)
                + "</div>",
                unsafe_allow_html=True,
            )

    return {
        "categories": list(cats),
        "ratings": list(ratings),
        "tiers": list(tiers),
        "segments": list(segments),
        "themes": list(themes),
        "search": search_q.strip(),
        "descriptive_only": desc_only,
        "anomalies_only": anom_only,
        "is_active": is_active,
        "is_rating_filtered": is_rat_filtered,
        "is_segment_filtered": is_seg_filtered,
        "is_tier_filtered": is_tier_filtered,
        "all_categories": avail["cats"],
        "all_ratings": avail["ratings"],
        "all_tiers": avail["tiers"],
        "all_segments": avail["segments"],
        "all_themes": avail["themes"],
    }


def apply_navbar_filters(
    aspects_df: pd.DataFrame,
    students_df: pd.DataFrame,
    filter_state: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all synchronized navbar filters to aspect & student DataFrames."""
    selected_cats = filter_state["categories"]
    selected_ratings = filter_state["ratings"]
    selected_tiers = filter_state.get("tiers", filter_state.get("all_tiers", DETAIL_TIER_ORDER))
    selected_segments = filter_state.get("segments", filter_state.get("all_segments", SEGMENT_ORDER))
    all_ratings = filter_state.get("all_ratings", [-1, 0, 1, UNLABELED_KEY])
    search_q = filter_state.get("search", "").lower()

    df = aspects_df[
        aspects_df["aspect_key"].isin(selected_cats)
        & aspects_df["detail_tier"].isin(selected_tiers)
        & aspects_df["satisfaction_segment"].isin(selected_segments)
    ].copy()

    # Rating filter including explicit Unlabeled support
    if len(selected_ratings) == 0:
        df = df.iloc[0:0].copy()
    elif len(selected_ratings) < len(all_ratings):
        numeric_sel = [int(r) for r in selected_ratings if r != UNLABELED_KEY]
        include_unlabeled = UNLABELED_KEY in selected_ratings
        mask_num = df["sentiment_label"].notna() & df["sentiment_label"].astype("Int64").isin(numeric_sel)
        if include_unlabeled:
            df = df[mask_num | df["has_missing_label"].fillna(False)].copy()
        else:
            df = df[mask_num].copy()

    # Theme filter (matches any pipe-delimited theme in detected_themes when provided)
    if "themes" in filter_state:
        selected_themes = filter_state["themes"]
        all_themes = filter_state.get("all_themes", selected_themes)
        if len(selected_themes) == 0:
            df = df.iloc[0:0].copy()
        elif len(selected_themes) < len(all_themes):
            sel_set = set(selected_themes)
            theme_mask = df["detected_themes"].fillna("").astype(str).apply(
                lambda raw: any(t.strip() in sel_set for t in raw.split(" | ") if t.strip())
            )
            df = df[theme_mask].copy()

    if filter_state.get("descriptive_only", False):
        df = df[~df["is_generic_comment"].fillna(False)].copy()

    if filter_state.get("anomalies_only", False):
        df = df[df["is_label_anomaly_suspect"].fillna(False)].copy()

    if search_q:
        mask = (
            df["clean_comment"].fillna("").astype(str).str.lower().str.contains(search_q, regex=False)
            | df["raw_comment"].fillna("").astype(str).str.lower().str.contains(search_q, regex=False)
        )
        df = df[mask].copy()

    if not filter_state.get("is_active", False):
        filtered_students = students_df.copy()
    else:
        matching_ids = set(df["student_id"].unique())
        filtered_students = students_df[students_df["student_id"].isin(matching_ids)].copy()

    return df, filtered_students
