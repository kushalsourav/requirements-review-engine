"""v0.7.4: replays the lease run where Nemotron looped in step 2 and the rules extractor (missing 4 of
9 requirements) produced a "completed" review; plus the audit and verify model checks."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from reviewer.agent.models import ScriptedChatModel
from reviewer.agui import AguiSink
from reviewer.parse import parse_sections
from reviewer.pipeline import make_serializer, run_review

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
LEASE = (SAMPLES / "lease_insurance_clause.txt").read_text()
ADMITTED = json.loads((SAMPLES / "policy_admitted.json").read_text())
SECTIONS = parse_sections(LEASE)
A = {s.text.split()[0]: s.anchor for s in SECTIONS}          # "(a)" -> "Paragraph 3", "14.2" -> "Section 14.2"

LEASE_ITEMS = [
    {"line": "general_liability", "kind": "coverage_limit", "amount": 2000000, "basis": "per_occurrence",
     "anchor": A["(a)"], "quote": "Two Million Dollars ($2,000,000) for each occurrence"},
    {"line": "general_liability", "kind": "coverage_limit", "amount": 4000000, "basis": "aggregate",
     "anchor": A["(a)"], "quote": "Four Million Dollars ($4,000,000) general aggregate"},
    {"line": "umbrella", "kind": "coverage_limit", "amount": 5000000, "basis": "per_occurrence",
     "anchor": A["(b)"], "quote": "umbrella or excess liability coverage of $5,000,000"},
    {"line": "workers_comp", "kind": "other", "description": "workers' compensation as required by statute",
     "anchor": A["(c)"], "quote": "workers' compensation as required by statute"},
    {"line": "general_liability", "kind": "additional_insured", "anchor": "Section 14.2",
     "quote": "Landlord, its property manager and its lender shall be included as additional insureds"},
    {"line": "general_liability", "kind": "waiver_of_subrogation", "anchor": "Section 14.2",
     "quote": "Tenant's insurer shall waive all rights of subrogation against Landlord"},
    {"line": "any", "kind": "carrier_rating", "min_rating": "A-/VIII", "anchor": "Section 14.3",
     "quote": "rated not lower than A-/VIII by A.M. Best"},
    {"line": "any", "kind": "admitted_carrier", "anchor": "Section 14.3",
     "quote": "written by a company licensed in the state where the Premises are located"},
    {"line": "any", "kind": "notice_of_cancellation", "days": 30, "anchor": "Section 14.3",
     "quote": "thirty (30) days' notice prior to any cancellation"},
]
LOOP = 'Now ensure that we didn\'t miss any "additional_insured" maybe also "Landlord, its property manager".\n' * 40


def _msg(i, text="", calls=(), reasoning=""):
    return AIMessage(id=f"m{i}", content=text, additional_kwargs={"reasoning_content": reasoning} if reasoning else {},
                     tool_calls=[{"name": n, "id": f"c{i}{k}", "args": a} for k, (n, a) in enumerate(calls)])


def _counts(out):
    s = out["summary"]
    return s["met"], s["not_met"], s["needs_human"]


def test_lease_run_survives_the_loop_and_gets_4_4_1():
    script = [_msg(1, "Plan: 14.1 GL 2M/4M, umbrella 5M, WC statutory; 14.2 AI, waiver; 14.3 A-/VIII, licensed, 30 days."),
              _msg(2, "", [("record_requirements", {"items": LEASE_ITEMS})], reasoning=LOOP),     # loops: cut off
              _msg(3, "Recording all nine.", [("record_requirements", {"items": LEASE_ITEMS})]),  # after the nudge
              _msg(4, "Done.", [("finish", {"notes": "draft"})]), _msg(5, "Done.", [("finish", {"notes": "9 recorded"})])]
    events = []
    out = run_review(LEASE, ADMITTED, emit=AguiSink(events.append), fallback_factory=lambda: [],
                     agent_model_factory=lambda: (ScriptedChatModel(script=script), "nemotron-replay"),
                     hooks={"legacy_review": True})
    assert any(e.get("name") == "harness.repetition_retry" for e in events)
    assert out["extractor"] == "agent · nemotron-replay" and len(out["requirements"]) == 9
    assert _counts(out) == (4, 5, 0)          # v0.9.2: WC "as required by statute" with no WC line is not met by code


def test_rules_only_lease_finds_all_nine_with_the_right_lines():
    out = run_review(LEASE, ADMITTED)
    got = {(r.line, r.kind) for r in out["requirements"]}
    assert ("general_liability", "additional_insured") in got and ("any", "waiver_of_subrogation") in got
    assert ("workers_comp", "other") in got and ("any", "carrier_rating") in got
    assert ("any", "notice_of_cancellation") in got and ("any", "admitted_carrier") in got
    assert len(out["requirements"]) == 9


def test_agent_failure_falls_back_to_rules_and_is_never_completed_unless_audited():
    def broken():
        raise RuntimeError("model does not support tool use")
    out = run_review(LEASE, ADMITTED, agent_model_factory=broken, fallback_factory=lambda: [])
    assert out["extractor"].startswith("rules (LLM fallback)") and out["status"] == "needs_human"
    assert "only the rules extractor ran" in out["summary"]["note"]
    # with an audit that checked the list (and found nothing missing), V4 no longer applies
    auditor = lambda: (ScriptedChatModel(script=[AIMessage(id="a", content='{"missing": []}')]), "auditor")
    out = run_review(LEASE, ADMITTED, agent_model_factory=broken, fallback_factory=lambda: [],
                     hooks={"audit_model_factory": auditor})
    assert out["audit"]["ok"] and "only the rules extractor ran" not in str(out["summary"].get("note"))


def test_audit_adds_a_missing_obligation_with_a_verified_quote_and_drops_made_up_ones():
    dpa = (SAMPLES / "enterprise_dpa_clause.txt").read_text()
    limits = [_msg(1, "", [("record_requirements", {"items": [
        {"line": "cyber", "kind": "coverage_limit", "amount": 3000000, "basis": "per_claim", "anchor": "Paragraph 7",
         "quote": "USD 3M each claim"}]})]), _msg(2, "", [("finish", {"notes": "d"})]), _msg(3, "", [("finish", {"notes": "d"})])]
    answer = json.dumps({"missing": [   # the rules can't see the tail; the audit can
        {"line": "any", "kind": "other", "description": "keep the cover for three years after the agreement ends",
         "anchor": "Section 12.1", "quote": "for three years after it ends"},
        {"line": "cyber", "kind": "coverage_limit", "amount": 3000000, "basis": "per_claim",
         "anchor": "Paragraph 7", "quote": "USD 3M each claim"},                                  # already recorded
        {"line": "cyber", "kind": "coverage_limit", "amount": 9000000, "basis": "per_claim",
         "anchor": "Paragraph 7", "quote": "cyber cover of $9,000,000"}]})                       # not in the contract
    out = run_review(dpa, ADMITTED, fallback_factory=lambda: [],
                     agent_model_factory=lambda: (ScriptedChatModel(script=limits), "s"),
                     hooks={"audit_model_factory": lambda: (ScriptedChatModel(script=[AIMessage(id="a", content=
                            "Here you go:\n```json\n" + answer + "\n```")]), "auditor")})
    audited = [(r.kind, r.source_anchor, f.rule) for r, f in zip(out["requirements"], out["findings"]) if r.origin == "audit"]
    assert audited == [("other", "Section 12.1", "R1.audit")]
    assert not any(r.value.get("amount") == 9000000 for r in out["requirements"])      # made-up quote rejected
    assert out["audit"]["proposed"] == 3 and out["audit"]["added"] == 1


def test_verify_questions_a_wrong_answer_and_asks_the_reviewer_once_more():
    saver = InMemorySaver(serde=make_serializer())
    items = [dict(i, confidence=0.6) if i["kind"] == "additional_insured" else i for i in LEASE_ITEMS]   # AI goes to a person
    script = lambda: [_msg(1, "", [("record_requirements", {"items": items})]),
                      _msg(2, "", [("finish", {"notes": "d"})]), _msg(3, "", [("finish", {"notes": "d"})])]
    concern = {"concerns": [{"index": 4, "suggested": "met",
                             "reason": "general_liability lists additional_insured in endorsements"}]}
    hooks = {"verify_model_factory": lambda: (ScriptedChatModel(script=[AIMessage(id="v", content=json.dumps(concern))]), "verifier")}
    events = []
    kw = dict(checkpointer=saver, thread_id="lease-verify", human_review=True, fallback_factory=lambda: [], hooks=hooks,
              emit=AguiSink(events.append),
              agent_model_factory=lambda: (ScriptedChatModel(script=script()), "s"))
    first = run_review(LEASE, ADMITTED, **kw)
    asked = {i["index"]: i for i in first["interrupt"]["items"]}
    assert 4 in asked and asked[4]["source"] == "agent"
    answers = [{"index": i, "decision": "not_met" if i == 4 else "needs_human"} for i in asked]     # AI answered wrongly
    second = run_review(LEASE, ADMITTED, resume=answers, **kw)
    assert second["interrupt"]["round"] == 2
    again = second["interrupt"]["items"]
    assert [i["index"] for i in again] == [4] and again[0]["previous"] == "not_met" and again[0]["suggested"] == "met"
    final = run_review(LEASE, ADMITTED, resume=[{"index": 4, "decision": "met", "note": "the verifier was right"}], **kw)
    ai = next(f for r, f in zip(final["requirements"], final["findings"]) if r.kind == "additional_insured")
    assert (ai.status, ai.rule) == ("met", "R0.human") and not final.get("interrupt")


    detail = next(patch["value"]["detail"] for event in events if event["type"] == "STATE_DELTA"
                  for patch in event["delta"] if patch["path"] == "/pipeline/review"
                  and patch["value"].get("detail", {}).get("round") == 2)
    assert detail == {"round": 2, "items": 1, "answered": 1, "changed": 1}


@pytest.mark.parametrize(("policy_name", "expected"), [("admitted", "met"), ("rrg", "not_met")])
def test_lease_license_recorded_as_other_is_a_carrier_check(policy_name, expected):
    items = [dict(item, kind="other", description="Licensed in the state") if item["kind"] == "admitted_carrier"
             else item for item in LEASE_ITEMS]
    script = [_msg(1, "Plan all nine"), _msg(2, calls=[("record_requirements", {"items": items})]),
              _msg(3, calls=[("finish", {})]), _msg(4, calls=[("finish", {})])]
    policy = json.loads((SAMPLES / f"policy_{policy_name}.json").read_text())
    result = run_review(LEASE, policy, fallback_factory=lambda: [],
                        agent_model_factory=lambda: (ScriptedChatModel(script=script), "lease"))
    assert len(result["requirements"]) == 9
    finding, = [f for r, f in zip(result["requirements"], result["findings"]) if r.kind == "admitted_carrier"]
    assert (finding.status, finding.rule) == (expected, "R4.admitted")


@pytest.mark.parametrize(("retry_answer", "expected_ok"), [('{"missing": []}', True), ("still no JSON", False)])
def test_audit_retries_once_and_emits_diagnostics(monkeypatch, retry_answer, expected_ok):
    monkeypatch.setenv("AUDIT", "on")
    monkeypatch.setenv("EXTRACTOR", "rules")
    model = ScriptedChatModel(script=[AIMessage(content=""), AIMessage(content=retry_answer)])
    events = []
    result = run_review(LEASE, ADMITTED, emit=AguiSink(events.append),
                        hooks={"audit_model_factory": lambda: (model, "scripted auditor")})
    assert model.calls == 2
    audit = result["audit"]
    assert audit["ok"] is expected_ok and audit["attempts"] == 2
    assert audit["failures"][0] == {"error": "answer was not the JSON asked for", "raw": ""}
    if not expected_ok:
        assert any(patch["path"] == "/pipeline/audit" and patch["value"].get("detail", {}).get("raw") == retry_answer
                   for event in events if event["type"] == "STATE_DELTA" for patch in event["delta"])
