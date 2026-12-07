import json
from decimal import Decimal
from pathlib import Path
from threading import Barrier

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from reviewer.agent.models import ScriptedChatModel
from reviewer.agent.tools import ToolContext, build_tools
from reviewer.agui import AguiSink
from reviewer.basis import quote_basis
from reviewer.compare import compare
from reviewer.crosscheck import reconcile, shadow_index
from reviewer.eval import _scripted
from reviewer.eval_metrics import score_evaluator
from reviewer.gold import candidate
from reviewer.judge import facts, sanitize
from reviewer.pipeline import _extractor_choice, make_serializer, run_review
from reviewer.evaluator import selected_model
from reviewer.schemas import Requirement, Section, parse_policy

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "samples" / "policy_admitted.json").read_text())


def limit(amount=1e6, basis="per_occurrence", quote="Maintain $1,000,000 of GL", anchor="Section 1"):
    return Requirement(kind="coverage_limit", line="general_liability", value={"amount": amount, "basis": basis},
                       source_text=quote, source_anchor=anchor, confidence=.95)


def endorsement(kind, anchor, quote):
    return Requirement(kind=kind, line="general_liability", value={},
                       source_text=quote, source_anchor=anchor, confidence=.9)


def second(reqs):
    return {"status": "available", "model": "gemini:fixture", "requirements": reqs}


def test_three_way_routes_all_states_and_merges_the_per_event_alias():
    main = [limit(), limit(basis="per_claim"), limit(2e6, anchor="Section 2"),
            endorsement("waiver_of_subrogation", "Section 4", "Waiver of subrogation")]
    shadow = [limit(basis="per_claim"), limit(3e6, anchor="Section 2")]
    rules = [endorsement("additional_insured", "Section 5", "Additional insured on GL")]
    reqs, live, remap = reconcile(main, second(shadow), rules, parse_policy(POLICY))
    assert len(reqs) == 4 and remap[0] == remap[1]
    assert live["counts"] == {"agree": 1, "miss": 1, "extra": 1, "conflict": 1}
    assert live["items"][-1]["reason"].endswith("rules only.")
    findings = compare(reqs, parse_policy(POLICY), shadow=shadow_index(live))
    assert [f.rule for f in findings] == ["R4.limit", "R1.conflict", "R1.extra", "R1.shadow"]
    metrics = score_evaluator([{"line": "general_liability", "kind": "coverage_limit",
                                "value": {"amount": 3e6, "basis": "per_occurrence"}, "status": "not_met"}], live)
    assert metrics["confirmed_conflicts"] == metrics["conflicts"] == 1


@pytest.mark.parametrize(("file", "policy_name", "counts"), [
    ("msa_insurance_clause.txt", "policy_rrg.json", {"met": 5, "not_met": 6, "needs_human": 0}),
    ("enterprise_dpa_clause.txt", "policy_rrg.json", {"met": 5, "not_met": 3, "needs_human": 1}),
    ("lease_insurance_clause.txt", "policy_lease_bundle.json", {"met": 5, "not_met": 4, "needs_human": 0}),
])
def test_samples_with_independent_recorded_readers(monkeypatch, file, policy_name, counts):
    monkeypatch.setenv("AUDIT", "off")
    monkeypatch.setenv("AGENT_PLAN", "off")
    monkeypatch.setenv("AGENT_SELF_REVIEW", "off")
    rendezvous = Barrier(2)
    calls, events = [], []
    trial = {"config": {"plan": False}, "gold": {"contract": file}}
    document = (ROOT / "samples" / file).read_text()
    policy = json.loads((ROOT / "samples" / policy_name).read_text())

    def factory(name):
        rendezvous.wait(timeout=8)
        model, _ = _scripted(trial)
        return model, name

    result = run_review(document, policy, emit=AguiSink(events.append),
                        agent_model_factory=lambda: factory("openrouter:main-fixture"),
                        hooks={"legacy_review": False, "main_label": "openrouter:main-fixture",
                               "evaluator_factory": lambda: factory("gemini:other-fixture"),
                               "evaluator_recorder": calls.append})
    assert result["live_eval"]["status"] == "available"
    assert {k: result["summary"][k] for k in counts} == counts
    assert result["live_eval"]["agreement_rate"] == 1
    assert sum(counts.values()) == len(result["findings"])
    assert any(ev.get("source") == "evaluator" and ev["type"].startswith("TOOL_CALL") for ev in events)
    assert calls and all("check_requirements" not in c["request"]["tools"] for c in calls)
    prompt = json.dumps(calls[0]["request"])
    assert policy_name not in prompt and "policy_number" not in prompt and "openrouter:main-fixture" not in prompt


def test_evaluator_failure_leaves_the_review_available(monkeypatch):
    monkeypatch.setenv("AUDIT", "off")
    def broken():
        raise RuntimeError("fixture evaluator unavailable")
    out = run_review("1. Keep general liability insurance with $1,000,000 per occurrence.", POLICY,
                     hooks={"legacy_review": False, "evaluator_factory": broken})
    assert out["status"] == "completed"
    assert out["live_eval"]["status"] == "unavailable"
    assert "fixture evaluator unavailable" in out["live_eval"]["reason"]


def test_two_keys_select_openrouter_as_main_and_gemini_as_evaluator(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    assert _extractor_choice() == "agent"
    assert selected_model({}) == ("gemini", "gemini-3.5-flash")


def test_same_model_refused_even_when_openrouter_route_has_free_suffix(monkeypatch):
    monkeypatch.setenv("AUDIT", "off")
    def unexpected():
        pytest.fail("same model was invoked as evaluator")
    out = run_review("1. Keep general liability insurance with $1,000,000 per occurrence.", POLICY,
                     hooks={"legacy_review": False, "main_label": "openrouter:fixture",
                            "evaluator_label": "openrouter:fixture:free", "evaluator_factory": unexpected})
    assert "same model" in out["live_eval"]["reason"]


def test_basis_from_quote_overrides_recorded_basis():
    quote = "Tech E&O of $2,000,000 for each claim"
    ctx = ToolContext([Section(anchor="Section 1", text=quote)], None)
    record = next(t for t in build_tools(ctx) if t.name == "record_requirement")
    result = record.invoke({"kind": "coverage_limit", "line": "tech_eo", "amount": 2000000, "basis": "per_occurrence",
                            "anchor": "Section 1", "quote": quote})
    assert "basis corrected" in result
    assert ctx.requirements[0].value["basis"] == "per_claim" and ctx.basis_corrections


def test_equal_amounts_with_distinct_bases_remain_ambiguous_in_a_shared_quote():
    quote = "$3,000,000 per claim and $3,000,000 aggregate"
    assert quote_basis(quote, 3_000_000) is None
    reqs = [limit(3e6, basis=basis, quote=quote) for basis in ("per_claim", "aggregate")]
    assert len(reconcile(reqs, second(reqs), reqs, parse_policy(POLICY))[0]) == 2


def test_report_replaces_a_cyber_amount_misattributed_to_the_policy():
    allowed = {("amount", Decimal("2000000")), ("amount", Decimal("3000000")), ("days", 30)}
    template = {"email": "Please raise your cyber limit to $3M.", "gaps": ["Required $3M; policy has $2M in cyber."]}
    report = {"email": "Your policy has $3M in cyber. Send a $9M certificate within 45 days.",
              "gaps": ["The policy has $3M in cyber."]}
    repaired, invalid = sanitize(report, template, allowed, parse_policy(POLICY))
    assert repaired["email"] == template["email"] and repaired["gaps"] == template["gaps"]
    assert len(invalid) == 2 and "policy amount: 3000000" in invalid[0]["unsupported"]
    assert facts("A.M. Best rating of A- VII and thirty days") >= {("rating_size", ("A-", "VII")), ("days", 30)}


def test_reviewer_crosscheck_answer_creates_an_unreviewed_gold_candidate(monkeypatch):
    monkeypatch.setenv("AUDIT", "off")
    monkeypatch.setenv("VERIFY", "off")
    monkeypatch.setenv("AGENT_PLAN", "off")
    monkeypatch.setenv("AGENT_SELF_REVIEW", "off")
    contract = "1. Keep general liability insurance with $1,000,000 per occurrence."
    empty = lambda: (ScriptedChatModel(script=[AIMessage(content="", tool_calls=[
        {"name": "finish", "args": {}, "id": "end"}])]), "openrouter:empty")
    config = dict(checkpointer=InMemorySaver(serde=make_serializer()), thread_id="gold-test",
                  agent_model_factory=empty, hooks={"legacy_review": False, "evaluator_enabled": False})
    pending = run_review(contract, POLICY, **config)
    assert [r["rule"] for r in pending["interrupt"]["items"]] == ["R1.shadow"]
    final = run_review(contract, POLICY, resume=[{"index": 0, "decision": "met", "note": "Confirmed"}], **config)
    gold = candidate("a17b7007-0b69-4c42-bec4-3c5855ef6601", final)
    assert gold["status"] == "unreviewed" and gold["expected_counts"]["met"] == 1
    assert gold["expected"][0]["reviewer_answer"] == "met" and gold["expected"][0]["note"] == "Confirmed"
    assert gold["contract_text"] == contract and gold["policy_data"]["policy_number"] == POLICY["policy_number"]


def test_multi_policy_carrier_checks_every_carrier_and_selects_line_policy():
    bundle = json.loads((ROOT / "samples" / "policy_lease_bundle.json").read_text())
    bundle[1]["carrier"]["admitted"] = False
    reqs = [limit(), Requirement(line="any", kind="admitted_carrier", source_text="licensed in the state",
                                 source_anchor="Section 1", confidence=.95)]
    findings = compare(reqs, parse_policy(bundle))
    assert findings[0].status == "met" and findings[1].status == "not_met"
    assert "WC-SAMPLE-2026" in findings[1].reason
