"""v0.7.2: plan step, kind × line self-review, structured finish, string batches, crash resume
mid-agent, cancel, circuit breaker, cost, recordings and replay."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from reviewer.agent.harness import Budget, run_agent
from reviewer.agent.models import ScriptedChatModel
from reviewer.agent.scripts import msa_script
from reviewer.agui import AguiSink
from reviewer.breaker import MemoryBreaker
from reviewer.cost import review_cost
from reviewer.errors import Cancelled
from reviewer.parse import parse_sections
from reviewer.pipeline import run_review
from reviewer.replay import replay
from reviewer.schemas import Policy

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
CONTRACT = (SAMPLES / "msa_insurance_clause.txt").read_text()
POLICY = json.loads((SAMPLES / "policy_rrg.json").read_text())
SECTIONS = parse_sections(CONTRACT)
FIXTURES = sorted((Path(__file__).parent / "fixtures" / "replays").glob("*.json"))


def _run(script, **kw):
    events = []
    out = run_agent(ScriptedChatModel(script=script), "scripted", SECTIONS, Policy.model_validate(POLICY),
                    AguiSink(events.append), **kw)
    return out, events


def _results(events):
    return [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]


def _finish(i="f", **args):
    return AIMessage(id=f"fin{i}", content="Done.", tool_calls=[{"name": "finish", "id": i, "args": {"notes": "n", **args}}])


GL = {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
      "anchor": "Section 9.1", "quote": "$1,000,000 per occurrence"}
NOTICE_NO_DAYS = {"line": "any", "kind": "notice_of_cancellation", "anchor": "Section 9.5",
                  "quote": "at least 30 days' prior written notice of cancellation"}


# ---------- the two fixes from the v0.7.1 Nemotron run ----------
def test_batch_sent_as_a_json_string_is_accepted_and_days_come_from_the_quote():
    script = [AIMessage(id="m1", content="Recording.", tool_calls=[{"name": "record_requirements", "id": "c1",
                        "args": {"items": json.dumps([GL, NOTICE_NO_DAYS])}}]), _finish("f1"), _finish("f2")]
    out, events = _run(script)
    res = _results(events)[0]
    assert "item 1: OK" in res and "item 2: OK #1 notice 30d" in res
    assert [r.value for r in out["requirements"][:2]] == [{"amount": 1000000.0, "basis": "per_occurrence"}, {"days": 30}]


# ---------- agent loop ----------
def test_plan_step_then_batch():
    script = msa_script()                       # its first turn is a plan without tool calls
    out, events = _run(script)
    assert out["stats"]["plan"].startswith("Plan, by section") and out["stats"]["stop_reason"] == "finished"
    assert any(e.get("name") == "harness.plan" for e in events)


def test_self_review_checklist_is_kind_by_line():
    script = [AIMessage(id="m1", content="r", tool_calls=[{"name": "record_requirements", "id": "c1", "args": {"items": [GL]}}]),
              _finish("f1"), _finish("f2")]
    _, events = _run(script)
    checklist = next(r for r in _results(events) if r.startswith("SELF-REVIEW"))
    assert "- general_liability: limits per_occurrence · additional insured none" in checklist
    assert "- tech_eo: limits NONE" in checklist and "- cyber: limits NONE" in checklist   # mentioned, nothing recorded
    assert "Carrier-level:" in checklist and "- rating: none" in checklist


def test_finish_is_a_validated_report():
    script = [AIMessage(id="m1", content="r", tool_calls=[{"name": "record_requirements", "id": "c1", "args": {"items": [GL]}}]),
              _finish("f1"), _finish("f2", sections_with_requirements=["Section 9.1"], open_questions="no tail period stated")]
    out, _ = _run(script)
    rep = out["stats"]["report"]
    assert rep["sections_with_requirements"] == ["Section 9.1"] and rep["open_questions"] == ["no tail period stated"]


# ---------- harness ----------
class MemProgress:
    def __init__(self):
        self.state = None

    def load(self):
        return self.state

    def save(self, s):
        self.state = json.loads(json.dumps(s, default=str))


def test_crash_mid_agent_resumes_from_recorded_progress():
    progress = MemProgress()
    first = [AIMessage(id="m1", content="r", tool_calls=[{"name": "record_requirements", "id": "c1", "args": {"items": [GL]}}])]
    boom = ScriptedChatModel(script=first + [AIMessage(id="x", content="never")], fail_at=2)    # dies on call 2
    b = Budget(); b.rate_limit_retries = 0
    try:
        run_agent(boom, "s", SECTIONS, Policy.model_validate(POLICY), AguiSink(lambda e: None), b, progress=progress)
    except Exception:  # noqa: BLE001 — the "crash"
        pass
    assert len(progress.state["requirements"]) == 1                          # saved after the tool call
    second = [AIMessage(id="m2", content="Only the rest.", tool_calls=[{"name": "record_requirements", "id": "c2",
              "args": {"items": [NOTICE_NO_DAYS]}}]), _finish("f1"), _finish("f2")]
    out, events = _run(second, progress=progress)
    assert out["stats"]["resumed_from"] == 1 and out["stats"]["requirements"] == 2
    assert any(e.get("name") == "harness.resumed" for e in events)


def test_cancel_before_a_stage():
    with pytest.raises(Cancelled):
        run_review(CONTRACT, POLICY, hooks={"should_cancel": lambda: True})


def test_cancel_inside_the_agent_loop_raises_not_falls_back():
    asked = {"n": 0}

    def should_cancel():                   # checked before every model call: allow two, then cancel
        asked["n"] += 1
        return asked["n"] > 2
    events = []
    with pytest.raises(Cancelled):
        run_agent(ScriptedChatModel(script=msa_script()), "s", SECTIONS, Policy.model_validate(POLICY),
                  AguiSink(events.append), should_cancel=should_cancel)
    assert any(e.get("name") == "harness.cancelled" for e in events)
    with pytest.raises(Cancelled):         # through the pipeline: no rules fallback
        asked["n"] = 0
        run_review(CONTRACT, POLICY, agent_model_factory=lambda: (ScriptedChatModel(script=msa_script()), "s"),
                   fallback_factory=lambda: [], hooks={"should_cancel": lambda: asked.__setitem__("n", asked["n"] + 1) or asked["n"] > 6})


def test_circuit_breaker_skips_a_failing_model():
    clock = {"t": 1000.0}
    br = MemoryBreaker(failures=2, cooldown_s=60, clock=lambda: clock["t"])
    br.failure("a"); assert br.allow("a")
    br.failure("a"); assert not br.allow("a") and br.state("a")["retry_in_s"] == 60
    clock["t"] += 61
    assert br.allow("a")                            # half open: one try
    br.success("a"); assert br.state("a")["failures"] == 0

    br = MemoryBreaker(failures=1, cooldown_s=300)
    br.failure("primary", "500")
    backup = ScriptedChatModel(script=[AIMessage(id="b1", content="r", tool_calls=[{"name": "record_requirements", "id": "c1",
                               "args": {"items": [GL]}}]), _finish("f1"), _finish("f2")])
    events = []
    out = run_agent(ScriptedChatModel(script=[]), "primary", SECTIONS, Policy.model_validate(POLICY), AguiSink(events.append),
                    fallbacks=[(backup, "backup")], breaker=br)
    assert out["stats"]["models_used"] == ["backup"]
    assert any(e.get("name") == "harness.circuit_open" and e["value"]["model"] == "primary" for e in events)


def test_cost():
    assert review_cost({"openrouter:nvidia/x:free": {"input": 9000, "output": 900}})[0] == 0.0
    assert review_cost({"scripted": {"input": 1, "output": 1}})[0] == 0.0
    assert review_cost({"gemini:gemini-2.5-flash": {"input": 1, "output": 1}})[0] is None       # unknown price: no guess
    total, per = review_cost({"anthropic:x": {"input": 1000, "output": 10, "reported_cost": 0.0123}})
    assert total == 0.0123 and per == {"anthropic:x": 0.0123}


def test_every_model_call_is_recorded():
    calls = []
    run_review(CONTRACT, POLICY, agent_model_factory=lambda: (ScriptedChatModel(script=msa_script()), "s"),
               fallback_factory=lambda: [], hooks={"recorder": calls.append})
    assert [c["step"] for c in calls] == list(range(1, len(calls) + 1)) and calls[0]["planning"] is True
    assert calls[0]["request"]["tools"] == [] and calls[1]["request"]["tools"]
    assert all(c["response"] and c["request"]["messages"] for c in calls)


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_recorded_runs_replay_to_the_same_findings(path):
    _, diffs = replay(json.loads(path.read_text()))
    assert diffs == []
