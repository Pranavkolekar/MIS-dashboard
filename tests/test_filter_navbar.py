"""Tests for Top Navbar, Expanded Checkbox Filters, Cross-Page Sync, and Empty States."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import ASPECT_KEYS, CLEANED_ASPECT_CSV_PATH, CLEANED_STUDENT_CSV_PATH
from utils.filter_navbar import (
    DETAIL_TIER_ORDER,
    SEGMENT_ORDER,
    STATE_ANOM_ONLY,
    STATE_CATS,
    STATE_DESC_ONLY,
    STATE_RATINGS,
    STATE_SEARCH,
    STATE_SEGMENTS,
    STATE_THEMES,
    STATE_TIERS,
    UNLABELED_KEY,
    apply_navbar_filters,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_PAGES = [ROOT / "app.py"] + sorted((ROOT / "pages").glob("*.py"))


def test_apply_navbar_filters_combined_labwork_negative() -> None:
    aspects_df = pd.read_csv(CLEANED_ASPECT_CSV_PATH)
    students_df = pd.read_csv(CLEANED_STUDENT_CSV_PATH)

    state = {
        "categories": ["labwork"],
        "ratings": [-1],
        "search": "",
        "is_active": True,
        "all_categories": list(ASPECT_KEYS),
        "all_ratings": [-1, 0, 1, UNLABELED_KEY],
    }
    f_asp, f_stu = apply_navbar_filters(aspects_df, students_df, state)
    assert len(f_asp) == 37
    assert set(f_asp["aspect_key"].unique()) == {"labwork"}
    assert set(f_asp["sentiment_label"].astype(int).unique()) == {-1}
    assert len(f_stu) == f_asp["student_id"].nunique()


def test_apply_navbar_filters_additional_dimensions() -> None:
    aspects_df = pd.read_csv(CLEANED_ASPECT_CSV_PATH)
    students_df = pd.read_csv(CLEANED_STUDENT_CSV_PATH)

    # Unlabeled-only filter
    unlabeled_state = {
        "categories": list(ASPECT_KEYS),
        "ratings": [UNLABELED_KEY],
        "tiers": list(DETAIL_TIER_ORDER),
        "segments": list(SEGMENT_ORDER),
        "is_active": True,
        "all_categories": list(ASPECT_KEYS),
        "all_ratings": [-1, 0, 1, UNLABELED_KEY],
    }
    f_unlab, _ = apply_navbar_filters(aspects_df, students_df, unlabeled_state)
    assert len(f_unlab) == 5
    assert f_unlab["has_missing_label"].all()

    # Anomalies-only filter
    anom_state = {
        "categories": list(ASPECT_KEYS),
        "ratings": [-1, 0, 1, UNLABELED_KEY],
        "anomalies_only": True,
        "is_active": True,
        "all_categories": list(ASPECT_KEYS),
        "all_ratings": [-1, 0, 1, UNLABELED_KEY],
    }
    f_anom, _ = apply_navbar_filters(aspects_df, students_df, anom_state)
    assert len(f_anom) == 4
    assert f_anom["is_label_anomaly_suspect"].all()

    # Descriptive-only + Detail Tier + Keyword Search
    search_state = {
        "categories": ["labwork"],
        "ratings": [-1],
        "tiers": ["Detailed (6-20 words)", "In-Depth (21+ words)"],
        "descriptive_only": True,
        "search": "equipment",
        "is_active": True,
        "all_categories": list(ASPECT_KEYS),
        "all_ratings": [-1, 0, 1, UNLABELED_KEY],
    }
    f_asp, _ = apply_navbar_filters(aspects_df, students_df, search_state)
    assert len(f_asp) > 0
    assert f_asp["clean_comment"].str.lower().str.contains("equipment").all()
    assert (~f_asp["is_generic_comment"]).all()


def test_navbar_checkbox_select_clear_search_and_reset_in_apptest() -> None:
    page1 = ROOT / "pages" / "01_Executive_Overview.py"
    at = AppTest.from_file(str(page1), default_timeout=20)
    at.run()
    assert not at.exception

    assert len(at.session_state[STATE_CATS]) == 6
    assert at.session_state[STATE_RATINGS] == [-1, 0, 1, UNLABELED_KEY]
    assert len(at.session_state[STATE_TIERS]) == 4
    assert len(at.session_state[STATE_SEGMENTS]) == 4
    assert len(at.session_state[STATE_THEMES]) > 0
    assert at.session_state[STATE_SEARCH] == ""
    assert at.session_state[STATE_DESC_ONLY] is False
    assert at.session_state[STATE_ANOM_ONLY] is False

    # Clear Category selection, then re-enable via Select All
    at.button(key="p01_cat_clear").click().run()
    assert not at.exception
    assert at.session_state[STATE_CATS] == []

    at.checkbox(key="p01_cat_all").check().run()
    assert not at.exception
    assert len(at.session_state[STATE_CATS]) == 6

    # Uncheck Select All -> select only Lab Work (index 3)
    at.checkbox(key="p01_cat_all").uncheck().run()
    at.checkbox(key="p01_cat_3").check().run()
    assert at.session_state[STATE_CATS] == ["labwork"]

    # Narrow Rating to -1 (index 0)
    at.checkbox(key="p01_rat_all").uncheck().run()
    at.checkbox(key="p01_rat_0").check().run()
    assert at.session_state[STATE_RATINGS] == [-1]

    # Toggle Descriptive only and Anomalies only checkboxes + search
    at.checkbox(key="p01_desc_only").check().run()
    assert at.session_state[STATE_DESC_ONLY] is True
    at.checkbox(key="p01_anom_only").check().run()
    assert at.session_state[STATE_ANOM_ONLY] is True
    at.text_input(key="p01_search_box").set_value("equipment").run()
    assert not at.exception
    assert at.session_state[STATE_SEARCH] == "equipment"

    # Reset restores all defaults
    at.button(key="p01_reset_btn").click().run()
    assert not at.exception
    assert len(at.session_state[STATE_CATS]) == 6
    assert at.session_state[STATE_RATINGS] == [-1, 0, 1, UNLABELED_KEY]
    assert len(at.session_state[STATE_TIERS]) == 4
    assert len(at.session_state[STATE_SEGMENTS]) == 4
    assert at.session_state[STATE_SEARCH] == ""
    assert at.session_state[STATE_DESC_ONLY] is False
    assert at.session_state[STATE_ANOM_ONLY] is False


@pytest.mark.parametrize("page_path", ALL_PAGES, ids=[p.name for p in ALL_PAGES])
def test_all_pages_render_cleanly_under_filtered_and_empty_states(page_path: Path) -> None:
    # 1. Filtered slice persisted across real multi-page switch from app.py
    at_filtered = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at_filtered.session_state[STATE_CATS] = ["labwork"]
    at_filtered.session_state[STATE_RATINGS] = [1]
    at_filtered.session_state[STATE_TIERS] = ["Single-Word"]
    at_filtered.session_state[STATE_SEARCH] = "good"
    at_filtered.run()
    if page_path.name != "app.py":
        at_filtered.switch_page(f"pages/{page_path.name}").run()
    assert not at_filtered.exception, f"Filtered exception on {page_path.name}: {at_filtered.exception}"
    assert at_filtered.session_state[STATE_CATS] == ["labwork"]
    assert at_filtered.session_state[STATE_RATINGS] == [1]
    assert at_filtered.session_state[STATE_SEARCH] == "good"

    # 2. Zero-row slice across real multi-page switch from app.py
    at_empty = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at_empty.session_state[STATE_CATS] = []
    at_empty.session_state[STATE_RATINGS] = []
    at_empty.session_state[STATE_SEARCH] = "nonexistent_xyz_123"
    at_empty.run()
    if page_path.name != "app.py":
        at_empty.switch_page(f"pages/{page_path.name}").run()
    assert not at_empty.exception, f"Empty-state exception on {page_path.name}: {at_empty.exception}"


def test_cross_page_slicer_persistence_into_story_and_explorer() -> None:
    """Verify filter changes on Overview persist via real switch_page into Campus Ops, Explorer & Story Slideshow."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    at.switch_page("pages/01_Executive_Overview.py").run()
    assert not at.exception

    at.checkbox(key="p01_cat_all").uncheck().run()
    at.checkbox(key="p01_cat_3").check().run()  # labwork
    at.checkbox(key="p01_rat_all").uncheck().run()
    at.checkbox(key="p01_rat_0").check().run()  # -1
    at.checkbox(key="p01_desc_only").check().run()
    at.text_input(key="p01_search_box").set_value("equipment").run()
    assert not at.exception

    for p_key, p_file in [
        ("p03", "pages/03_Exams_Labs_and_Campus.py"),
        ("p06", "pages/06_Feedback_Explorer.py"),
        ("p07", "pages/07_Story_Slideshow.py"),
    ]:
        at.switch_page(p_file).run()
        assert not at.exception
        assert at.checkbox(key=f"{p_key}_cat_3").value is True
        assert at.checkbox(key=f"{p_key}_cat_0").value is False
        assert at.checkbox(key=f"{p_key}_rat_0").value is True
        assert at.checkbox(key=f"{p_key}_desc_only").value is True
        assert at.text_input(key=f"{p_key}_search_box").value == "equipment"

    # Reset from Story Slideshow and verify persistence back on Overview
    at.button(key="p07_reset_btn").click().run()
    assert not at.exception
    at.switch_page("pages/01_Executive_Overview.py").run()
    assert not at.exception
    assert len(at.session_state[STATE_CATS]) == 6
    assert at.session_state[STATE_SEARCH] == ""
    assert at.session_state[STATE_DESC_ONLY] is False
