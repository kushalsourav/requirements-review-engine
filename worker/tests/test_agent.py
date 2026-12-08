import json
from collections import defaultdict
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from reviewer.agent.harness import Budget, cross_check, rate_limit_wait, run_agent
from reviewer.agent.models import ScriptedChatModel
from reviewer.agent.scripts import msa_script
from reviewer.agui import AguiSink
from reviewer.parse import parse_sections
from reviewer.pipeline import run_review
from reviewer.schemas import Policy

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
CONTRACT = (SAMPLES / "msa_insurance_clause.txt").read_text()
POLICY = json.loads((SAMPLES / "policy_rrg.json").read_text())
SECTIONS = parse_sections(CONTRACT)


def _agent(script, budget=None):
    events = []
    out = run_agent(ScriptedChatModel(script=script), "scripted", SECTIONS, Policy.model_validate(POLICY),
                    AguiSink(events.append), budget)
    return out, events


def _results(events):
    return [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]


def _custom(events, name):
    return [e["value"] for e in events if e["type"] == "CUSTOM" and e["name"] == name]


def test_full_review_streams_standard_agui_events():
    events = []
    out = run_review(CONTRACT, POLICY, emit=AguiSink(events.append, "rev", "run"),
                     agent_model_factory=lambda: (ScriptedChatModel(script=msa_script()), "scripted"))
    assert out["extractor"] == "agent · scripted" and len(out["requirements"]) == 11
    assert out["summary"]["met"] == 5 and out["summary"]["not_met"] == 6
    types = {e["type"] for e in events}
    assert {"STEP_STARTED", "STEP_FINISHED", "STATE_DELTA", "TEXT_MESSAGE_CONTENT", "TOOL_CALL_START",
            "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT", "REASONING_MESSAGE_CONTENT", "CUSTOM"} <= types
    assert not types & {"RUN_STARTED", "RUN_FINISHED", "MESSAGES_SNAPSHOT"}   # inner run is folded into the review run
    steps = [e["stepName"] for e in events if e["type"] == "STEP_STARTED"]
    assert steps[0] == "parse" and {"extract", "evaluator", "agent.model"} <= set(steps)
    assert steps.index("extract") < steps.index("compare") and steps.index("evaluator") < steps.index("compare")
    assert steps[-2:] == ["report", "judge"]


def test_every_tool_call_streams_parseable_args():
    _, events = _agent(msa_script())
    args = defaultdict(str)
    for e in events:
        if e["type"] == "TOOL_CALL_ARGS":
            args[e["toolCallId"]] += e["delta"]
    starts = [e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_START"]
    assert starts and all(json.loads(args[c]) is not None for c in starts)


def test_thought_text_is_streamed_in_pieces():
    _, events = _agent(msa_script())
    deltas = [e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
    # v0.10: token deltas are merged into ~250 ms / 400-char chunks; the text is unchanged
    assert len(deltas) > 1 and all(len(d) <= 400 + 40 for d in deltas) and "Recording everything in the contract in one batch" in "".join(deltas)


def test_batch_tool_needs_few_model_calls():
    out, _ = _agent(msa_script())
    assert out["stats"]["steps"] <= 6 and out["stats"]["requirements"] == 11   # plan + batch + fix + NY + 2 finishes


def test_one_bad_item_does_not_sink_the_batch():
    script = [AIMessage(id="m1", content="Batch with one bad item.", tool_calls=[{"name": "record_requirements", "id": "b1",
        "args": {"items": [
            {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
             "anchor": "Section 9.1", "quote": "$1,000,000 per occurrence"},
            {"line": "pets", "kind": "coverage_limit", "amount": 5, "basis": "aggregate", "anchor": "Section 9.1", "quote": "x"},
            {"line": "cyber", "kind": "coverage_limit", "amount": 2000000, "basis": "per_claim",
             "anchor": "Section 9.3", "quote": "$2,000,000 per claim"}]}}]),
        AIMessage(id="m2", content="Done.", tool_calls=[{"name": "finish", "id": "f", "args": {"notes": "x"}}])]
    out, events = _agent(script)
    r = _results(events)[0]
    assert "item 1: OK" in r and "item 2: REJECTED" in r and "item 3: OK" in r
    assert len([q for q in out["requirements"] if q.origin == "extractor"]) == 2


def test_fallback_model_takes_over_and_is_announced():
    class Broken(ScriptedChatModel):
        def _generate(self, *a, **k):
            raise RuntimeError("404 This model is unavailable for free")
        def _stream(self, *a, **k):
            raise RuntimeError("404 This model is unavailable for free")
    events = []
    out = run_agent(Broken(script=[]), "primary-free", SECTIONS, Policy.model_validate(POLICY), AguiSink(events.append),
                    fallbacks=[(ScriptedChatModel(script=msa_script()), "backup")])
    fb = _custom(events, "harness.model_fallback")
    assert fb and fb[0]["from"] == "primary-free" and fb[0]["to"] == "backup"
    assert out["stats"]["models_used"] == ["backup"] and out["stats"]["requirements"] == 11
    assert len(fb) == 1          # sticky: later calls go straight to the backup


def test_old_tool_results_are_cleared_from_context(monkeypatch):
    seen = []

    class Spy(ScriptedChatModel):
        def _stream(self, messages, *a, **k):
            seen.append([m.content for m in messages if m.type == "tool"])
            return super()._stream(messages, *a, **k)
    b = Budget(); b.context_trigger = 1; b.context_keep = 1
    run_agent(Spy(script=msa_script()), "spy", SECTIONS, Policy.model_validate(POLICY), AguiSink(lambda e: None), b)
    assert any("[cleared" in str(c) for c in seen[-1])


def test_rejected_quote_then_fixed_and_duplicate_guidance():
    script = msa_script()
    again = AIMessage(id="dup", content="Recording the New York requirement again.", tool_calls=[
        {"name": "record_requirement", "id": "d1", "args": {"line": "any", "kind": "admitted_carrier", "state": "NY",
         "anchor": "Section 9.4", "quote": "admitted to do business in the State of New York"}}])
    script.insert(3, again)
    out, events = _agent(script)
    res = _results(events)
    assert any("item 2: REJECTED" in r and "word-for-word" in r for r in res)
    dup = next(r for r in res if r.startswith("ALREADY RECORDED"))
    assert "Skip it" in dup and len(dup) < 120          # short replies keep the context small
    assert out["stats"]["requirements"] == 11 and out["stats"]["rejected"] == 1


def test_irrelevant_fields_are_ignored_not_rejected():
    # The real run that failed: admitted_carrier with basis "none" and amount 0 / "none"
    script = [AIMessage(id="m1", content="Recording the carrier rules one by one.", tool_calls=[
        {"name": "record_requirement", "id": "a1", "args": {"line": "any", "kind": "admitted_carrier", "basis": "none",
         "amount": "none", "anchor": "Section 9.4", "quote": "Policies issued by risk retention groups are not acceptable",
         "confidence": 1}},
        {"name": "record_requirement", "id": "a2", "args": {"line": "any", "kind": "carrier_rating", "min_rating": "A-/VII",
         "anchor": "Section 9.4", "quote": "A.M. Best rating of A- VII or better", "basis": "per_occurrence"}},
        {"name": "record_requirement", "id": "a3", "args": {"line": "any", "kind": "notice_of_cancellation", "days": "30 days",
         "anchor": "Section 9.5", "quote": "30 days' prior written notice of cancellation"}}]),
        AIMessage(id="m2", content="Done.", tool_calls=[{"name": "finish", "id": "f", "args": {"notes": "x"}}])]
    out, events = _agent(script)
    assert all(r.startswith("OK") for r in _results(events)[:3]), _results(events)
    kinds = {r.kind: r.value for r in out["requirements"] if r.origin == "extractor"}
    assert kinds["carrier_rating"] == {"min_rating": "A-", "min_size": "VII"} and kinds["notice_of_cancellation"] == {"days": 30}


def test_cross_check_adds_what_the_agent_missed():
    script = [AIMessage(id="m1", content="Only recording GL.", tool_calls=[
        {"name": "record_requirement", "id": "c1", "args": {"line": "general_liability", "kind": "coverage_limit",
         "amount": 1000000, "basis": "per_occurrence", "anchor": "Section 9.1", "quote": "$1,000,000 per occurrence"}},
        {"name": "finish", "id": "f", "args": {"notes": "done"}}])]
    out, events = _agent(script)
    cc = _custom(events, "harness.cross_check")[0]
    assert cc["agent_found"] == 1 and cc["missed_by_agent"] == 10
    review = run_review(CONTRACT, POLICY, agent_model_factory=lambda: (ScriptedChatModel(script=script), "s"))
    humans = [f for f in review["findings"] if f.status == "needs_human"]
    assert len(humans) == 10 and all(f.rule == "R1.shadow" and "rules only" in f.reason for f in humans)


def test_loop_detection_blocks_third_identical_call():
    call = {"name": "search_contract", "args": {"query": "insurance"}}
    script = [AIMessage(id=f"m{i}", content="Checking.", tool_calls=[{**call, "id": f"x{i}"}]) for i in range(3)]
    script.append(AIMessage(id="mf", content="ok", tool_calls=[{"name": "finish", "id": "f", "args": {"notes": "n"}}]))
    _, events = _agent(script)
    assert _results(events)[2].startswith("HARNESS") and _custom(events, "harness.loop_blocked")


def test_model_call_budget_and_warning():
    endless = [AIMessage(id=f"m{i}", content="Searching again.", tool_calls=[
        {"name": "search_contract", "id": f"s{i}", "args": {"query": f"term{i}"}}]) for i in range(40)]
    b = Budget(); b.max_steps = 5
    out, events = _agent(endless, b)
    assert out["stats"]["steps"] <= 5 and out["stats"]["stop_reason"] != "finished"
    assert _custom(events, "harness.budget_warning")


def test_rate_limit_is_retried_and_announced(monkeypatch):
    import asyncio
    import reviewer.agent.harness as h

    async def no_sleep(_):
        return None
    monkeypatch.setattr(h.asyncio, "sleep", no_sleep)
    model = ScriptedChatModel(script=msa_script(), fail_at=2)
    events = []
    out = run_agent(model, "scripted", SECTIONS, Policy.model_validate(POLICY), AguiSink(events.append))
    rl = _custom(events, "harness.rate_limited")
    assert rl and rl[0]["retry_in_s"] == 10 and out["stats"]["stop_reason"] == "finished"
    assert rl[0]["max_attempts"] == 2


def test_rate_limit_wait_parsing():
    class RL(Exception):
        status_code = 429
    assert rate_limit_wait(RL("quota"), 0) == 10
    assert rate_limit_wait(Exception("retryDelay: '40s' RESOURCE_EXHAUSTED"), 0) == 41
    assert rate_limit_wait(ValueError("bad schema"), 0) is None


def test_agent_failure_falls_back_to_rules():
    def broken():
        raise RuntimeError("model does not support tool use")
    out = run_review(CONTRACT, POLICY, agent_model_factory=broken)
    assert out["extractor"] == "rules (LLM fallback)" and len(out["findings"]) == 11


def test_cross_check_on_complete_run_adds_nothing():
    out, _ = _agent(msa_script())
    assert cross_check(SECTIONS, [r for r in out["requirements"] if r.origin == "extractor"]) == []



def test_hanging_model_times_out_and_falls_back():
    b = Budget(); b.model_timeout = 0.5
    events = []
    out = run_agent(ScriptedChatModel(script=msa_script(), delay=3), "slow", SECTIONS, Policy.model_validate(POLICY),
                    AguiSink(events.append), b, fallbacks=[(ScriptedChatModel(script=msa_script()), "backup")])
    assert _custom(events, "harness.model_timeout") and _custom(events, "harness.model_fallback")
    assert out["stats"]["models_used"] == ["backup"] and out["stats"]["requirements"] == 11


def test_openrouter_sdk_retries_are_disabled(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    from reviewer.agent.models import get_chat_model
    chat, _ = get_chat_model(provider="openrouter", model="x")
    assert chat.client.sdk_configuration.retry_config.strategy == "none"
