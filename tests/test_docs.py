"""Keep the in-app help, user guide and changelog in sync."""
import json
import re

import pytest

from reserving_platform.config import PROJECT_ROOT
from reserving_platform.reporting import feedback

PAGES = [PROJECT_ROOT / "dashboard" / "app.py", *sorted((PROJECT_ROOT / "dashboard" / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_help_and_feedback(page):
    src = page.read_text()
    titles = re.findall(r'page_help\("([^"]+)"\)', src)
    assert titles, f"{page.name} has no page_help(...) panel"
    assert 'feedback_form("' in src, f"{page.name} has no feedback form"
    for t in titles:
        assert feedback.guide_section(t), f"user guide has no section '## {t}'"


def test_guide_section_stops_at_next_heading():
    body = feedback.guide_section("Ask the Data")
    assert body.startswith("**What it answers:**") and "## " not in body


def test_unknown_section_raises():
    with pytest.raises(KeyError):
        feedback.guide_section("No Such Page")


def test_latest_changes_returns_newest_release_only():
    text = feedback.latest_changes(1)
    assert text.startswith("## ") and text.count("\n## ") == 0


def test_feedback_is_appended(tmp_path, monkeypatch):
    monkeypatch.setenv("RESERVING_PATH_REPORTS", str(tmp_path))
    feedback.record("Ask the Data", "Yes", "  great  ")
    entry = json.loads((tmp_path / "feedback.jsonl").read_text().splitlines()[-1])
    assert entry["page"] == "Ask the Data" and entry["comment"] == "great"
