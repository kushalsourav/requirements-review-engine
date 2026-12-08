"""ChatOpenRouter (langchain-openrouter) through the whole agent, against a local server that streams
like OpenRouter: reasoning deltas, text deltas, tool-call deltas, usage."""
import json
from collections import Counter
from pathlib import Path

import pytest

from reviewer.agui import AguiSink
from reviewer.pipeline import run_review
from tests import mock_openrouter

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


@pytest.fixture
def openrouter(monkeypatch):
    mock_openrouter.TURN["n"] = 0
    mock_openrouter.REQUESTS.clear()
    srv = mock_openrouter.serve()
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_MODEL", "nvidia/nemotron-mock")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("EVALUATOR", "off")        # this test is about the main agent's OpenRouter path
    monkeypatch.setenv("OPENROUTER_BASE_URL", f"http://127.0.0.1:{srv.server_address[1]}/api/v1")
    monkeypatch.setenv("OPENROUTER_DATA_COLLECTION", "deny")
    yield mock_openrouter.REQUESTS
    srv.shutdown()


def test_chat_openrouter_streams_reasoning_text_and_tools_as_agui(openrouter):
    events = []
    out = run_review((SAMPLES / "msa_insurance_clause.txt").read_text(),
                     json.loads((SAMPLES / "policy_rrg.json").read_text()),
                     emit=AguiSink(events.append, "rev-123", "run-1"))
    assert out["extractor"] == "agent · openrouter:nvidia/nemotron-mock"
    assert (out["summary"]["met"], out["summary"]["not_met"]) == (5, 6)
    c = Counter(e["type"] for e in events)
    assert c["REASONING_MESSAGE_CONTENT"] > 0 and c["TEXT_MESSAGE_CONTENT"] > 0 and c["TOOL_CALL_RESULT"] == 5   # batch, fix, NY item, self-review finish, final finish
    reasoning = "".join(e["delta"] for e in events if e["type"] == "REASONING_MESSAGE_CONTENT")
    assert "bundles four obligations" in reasoning


def test_chat_openrouter_sends_documented_options(openrouter):
    run_review((SAMPLES / "msa_insurance_clause.txt").read_text(), json.loads((SAMPLES / "policy_rrg.json").read_text()),
               emit=AguiSink(lambda e: None, "rev-123", "run-1"))
    plan, req = openrouter[0], openrouter[1]
    assert plan["tools"] == 0                                   # the PLAN step offers no tools
    assert req["stream"] is True and req["tools"] == 9
    assert req["reasoning"] == {"effort": "low", "summary": "auto"}
    assert req["provider"] == {"data_collection": "deny"}
    assert req["session_id"] == "review-rev-123"
    assert req["x_title"] == "Requirements Review Engine"
