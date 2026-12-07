"""The human-review pause: interrupt → checkpoint → resume with a reviewer's answers; and crash resume."""
import json
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from reviewer.agent.models import ScriptedChatModel
from reviewer.agui import AguiSink
from reviewer.pipeline import make_serializer, run_review

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
DPA = (SAMPLES / "enterprise_dpa_clause.txt").read_text()
ADMITTED = json.loads((SAMPLES / "policy_admitted.json").read_text())


def dpa_script():
    """An agent that records the DPA schedule, flags the conditional cyber clause and records the
    3-year tail as 'other' (the schema can't express a duration)."""
    items = [
        {"line": "tech_eo", "kind": "coverage_limit", "amount": 2000000, "basis": "per_claim", "anchor": "Paragraph 5",
         "quote": "USD 2M each claim"},
        {"line": "tech_eo", "kind": "coverage_limit", "amount": 2000000, "basis": "aggregate", "anchor": "Paragraph 5",
         "quote": "USD 2M annual aggregate"},
        {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
         "anchor": "Paragraph 6", "quote": "USD 1M each occurrence"},
        {"line": "general_liability", "kind": "coverage_limit", "amount": 2000000, "basis": "aggregate",
         "anchor": "Paragraph 6", "quote": "USD 2M aggregate"},
        {"line": "cyber", "kind": "coverage_limit", "amount": 3000000, "basis": "per_claim", "anchor": "Paragraph 7",
         "quote": "USD 3M each claim"},
        {"line": "any", "kind": "carrier_rating", "min_rating": "A", "anchor": "Paragraph 8", "quote": "rating of at least A"},
        {"line": "general_liability", "kind": "additional_insured", "anchor": "Paragraph 8",
         "quote": "naming Customer as additional insured on the CGL policy"},
        {"line": "any", "kind": "other", "anchor": "Section 12.1", "quote": "for three years after it ends",
         "description": "coverage must continue three years after the agreement ends"},
    ]
    return [
        AIMessage(id="d1", content="Recording Schedule 4 and the insurer rule; the 3-year tail can't be expressed, so it's 'other'.",
                  tool_calls=[{"name": "record_requirements", "id": "r1", "args": {"items": items}}]),
        AIMessage(id="d2", content="12.2 is conditional on processing personal data and a fee formula: flagging it.",
                  tool_calls=[{"name": "flag_for_human", "id": "f1", "args": {"anchor": "Section 12.2",
                               "reason": "Cyber limit becomes the greater of $5M or 2x annual fees if Customer Personal Data is processed."}}]),
        AIMessage(id="d3", content="Done.", tool_calls=[{"name": "finish", "id": "f2", "args": {"notes": "draft"}}]),
        AIMessage(id="d4", content="Checklist reviewed: nothing missing.", tool_calls=[{"name": "finish", "id": "f3",
                  "args": {"notes": "Schedule recorded; 12.2 flagged."}}]),
    ]


def _run(saver, thread, **kw):
    events = []
    out = run_review(DPA, ADMITTED, emit=AguiSink(events.append, thread, "r"), checkpointer=saver, thread_id=thread,
                     agent_model_factory=lambda: (ScriptedChatModel(script=dpa_script()), "scripted"),
                     fallback_factory=lambda: [], **kw)
    return out, events


def test_pause_then_resume_with_reviewer_answers():
    saver = InMemorySaver(serde=make_serializer())
    out, events = _run(saver, "t-dpa")
    assert "interrupt" in out and "summary" not in out                    # paused before summarize
    items = out["interrupt"]["items"]
    rules = {i["rule"] for i in items}
    assert "R2.other" in rules and out["interrupt"]["flags"][0]["anchor"] == "Section 12.2"
    assert any(e["type"] == "STEP_STARTED" and e["stepName"] == "review" for e in events)

    answers = [{"index": i["index"], "decision": "not_met", "note": "tail coverage not on the policy"} for i in items]
    done, events2 = _run(saver, "t-dpa", resume=answers)
    assert "interrupt" not in done and done["summary"]["reviewed_by_human"] == len(items)
    human_findings = [f for f in done["findings"] if f.rule == "R0.human"]
    assert len(human_findings) == len(items) and all(f.status == "not_met" for f in human_findings)
    assert done["status"] == "completed"                                    # every open item was decided
    # the agent did not run again on resume
    assert not any(e["type"] == "TOOL_CALL_START" for e in events2)


def test_without_a_checkpointer_nothing_pauses():
    out = run_review(DPA, ADMITTED, agent_model_factory=lambda: (ScriptedChatModel(script=dpa_script()), "s"),
                     fallback_factory=lambda: [])
    assert "interrupt" not in out and out["status"] == "needs_human"


def test_human_review_can_be_turned_off():
    out, _ = _run(InMemorySaver(serde=make_serializer()), "t-off", human_review=False)
    assert "interrupt" not in out and out["status"] == "needs_human"


def test_crash_resume_continues_from_checkpoint(monkeypatch):
    import reviewer.pipeline as p
    saver = InMemorySaver(serde=make_serializer())
    calls = {"n": 0}
    real = p._compare

    def flaky_compare(state, config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("worker crashed")
        return real(state, config)
    monkeypatch.setattr(p, "_compare", flaky_compare)
    model_calls = {"n": 0}

    def factory():
        model_calls["n"] += 1
        return ScriptedChatModel(script=dpa_script()), "s"
    try:
        run_review(DPA, ADMITTED, checkpointer=saver, thread_id="t-crash", agent_model_factory=factory,
                   fallback_factory=lambda: [], human_review=False)
    except RuntimeError:
        pass
    out = run_review(DPA, ADMITTED, checkpointer=saver, thread_id="t-crash", agent_model_factory=factory,
                     fallback_factory=lambda: [], human_review=False)
    # the agent's 8 + the $5M floor in 12.2 from the cross-check (the agent only flagged 12.2, without ids)
    assert out["summary"]["total"] == 9 and model_calls["n"] == 1         # the agent was not re-run
