"""Streamlit AppTest verification for app.py and all 7 dashboard pages via multi-page navigation."""

from __future__ import annotations

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
ALL_PAGES = [ROOT / "app.py"] + sorted((ROOT / "pages").glob("*.py"))


@pytest.mark.parametrize("page_path", ALL_PAGES, ids=[p.name for p in ALL_PAGES])
def test_page_renders_without_exception(page_path: Path) -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    if page_path.name != "app.py":
        at.switch_page(f"pages/{page_path.name}").run()
    assert not at.exception, f"Exception on {page_path.name}: {at.exception}"
    # Confirm Top Navbar renders all 8 navigation items ending with Story Slideshow
    assert len(at.page_link) >= 8
    assert at.page_link[7].label == "Story Slideshow"


def test_predictive_page_live_inference_button() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    at.switch_page("pages/05_Predictive_and_Sentiment_Analytics.py").run()
    assert not at.exception

    analyze_btns = [b for b in at.button if b.label == "Analyze Feedback"]
    assert len(analyze_btns) == 1
    analyze_btns[0].click().run()
    assert not at.exception


def test_explorer_page_filters_and_empty_search() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    at.switch_page("pages/06_Feedback_Explorer.py").run()
    assert not at.exception

    at.text_input(key="p06_search_box").set_value("zzzz_nonexistent_token_999").run()
    assert not at.exception

    at.radio[0].set_value(at.radio[0].options[1]).run()
    assert not at.exception


def test_story_slideshow_navigation_across_all_slides() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    at.switch_page("pages/07_Story_Slideshow.py").run()
    assert not at.exception
    assert at.session_state["_story_slide_index"] == 0

    for expected_idx in range(1, 7):
        at.button(key="story_next_btn").click().run()
        assert not at.exception
        assert at.session_state["_story_slide_index"] == expected_idx

    at.button(key="story_prev_btn").click().run()
    assert not at.exception
    assert at.session_state["_story_slide_index"] == 5

    at.button(key="story_jump_2").click().run()
    assert not at.exception
    assert at.session_state["_story_slide_index"] == 2
