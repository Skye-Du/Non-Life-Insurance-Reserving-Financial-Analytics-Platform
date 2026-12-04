"""Close pack identities and AI-commentary guardrails (no API calls: the Claude client is faked)."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from reserving_platform.close import commentary as cm

FACTS = {
    "total.pyd_pct_opening": {"value": "-1.5%", "description": "PYD share"},
    "medmal.ave_paid_ratio": {"value": "1.51", "description": "A/E"},
    "medmal.name": {"value": "Medical Malpractice", "description": "name"},
}


def _draft(**overrides):
    d = {
        "headline": "Reserves released {{total.pyd_pct_opening}} in 2007.",
        "overview": "Favourable development overall.",
        "lines": [{"lob": "medmal", "commentary": "{{medmal.name}} paid A/E was {{medmal.ave_paid_ratio}}."}],
        "exceptions": "Medical malpractice needs review.",
        "questions_for_review": ["Why did paid development exceed expectations?"],
    }
    d.update(overrides)
    return d


def test_validate_accepts_placeholders_and_years():
    assert cm.validate(_draft(), FACTS) == []


@pytest.mark.parametrize("bad,expect", [
    ({"overview": "Reserves fell 3.2% overall."}, "without a placeholder"),
    ({"overview": "Two of 6 lines released."}, "without a placeholder"),
    ({"overview": "See {{total.made_up}}."}, "unknown fact key"),
])
def test_validate_rejects_bare_numbers_and_unknown_keys(bad, expect):
    errors = cm.validate(_draft(**bad), FACTS)
    assert errors and expect in errors[0]


def test_render_substitutes_exact_values():
    out = cm.render(_draft(), FACTS)
    assert out["headline"] == "Reserves released -1.5% in 2007."
    assert out["lines"][0]["commentary"] == "Medical Malpractice paid A/E was 1.51."


def test_money_format():
    assert cm.money(2_424_940) == "$2.42bn"
    assert cm.money(-524_600) == "-$524.6m"
    assert cm.money(950) == "$950k"


class FakeClient:
    """Mimics client.beta.messages.create, returning queued drafts and recording the calls."""

    def __init__(self, drafts):
        self.drafts, self.calls = list(drafts), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(self.drafts.pop(0)))],
            stop_reason="end_turn", model="claude-opus-5-5", _request_id="req_test",
            usage=SimpleNamespace(input_tokens=100, output_tokens=50))


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Replace fact building and persistence so the test needs no database."""
    monkeypatch.setattr(cm, "build_facts", lambda pack, n: FACTS)
    stored = []
    monkeypatch.setattr(cm, "_store", stored.append)
    monkeypatch.setattr(cm, "_audit", lambda record, prompt: None)
    pack = {"close_rollforward": pd.DataFrame({"close_year": [2007], "lob": ["medmal"]})}
    return pack, stored


def test_generate_valid_first_time(offline):
    pack, stored = offline
    client = FakeClient([_draft()])
    rec = cm.generate_commentary(pack, client=client)
    assert rec["status"] == "draft" and rec["attempts"] == 1
    assert json.loads(rec["rendered_json"])["headline"] == "Reserves released -1.5% in 2007."
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert stored and stored[0]["commentary_id"] == rec["commentary_id"]


def test_generate_retries_once_then_passes(offline):
    pack, _ = offline
    client = FakeClient([_draft(overview="Reserves fell 3.2%."), _draft()])
    rec = cm.generate_commentary(pack, client=client)
    assert rec["status"] == "draft" and rec["attempts"] == 2
    retry_msg = client.calls[1]["messages"][-1]["content"]
    assert "3.2%" in retry_msg and "number rules" in retry_msg


def test_generate_marks_failed_validation_after_retry(offline):
    pack, _ = offline
    bad = _draft(overview="Reserves fell 3.2%.")
    rec = cm.generate_commentary(pack, client=FakeClient([bad, bad]))
    assert rec["status"] == "failed_validation"
    assert json.loads(rec["validation_errors"])


def test_refusal_raises(offline):
    pack, _ = offline
    client = FakeClient([_draft()])
    original = client.beta.messages.create
    client.beta.messages.create = lambda **kw: SimpleNamespace(**{**vars(original(**kw)), "stop_reason": "refusal"})
    with pytest.raises(cm.CommentaryError, match="declined"):
        cm.generate_commentary(pack, client=client)
