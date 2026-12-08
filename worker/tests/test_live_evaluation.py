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
from reviewer.judge import facts, sanitize
from tests.readings import reader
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
    document = (ROOT / "samples" / file).read_text()
    policy = json.loads((ROOT / "samples" / policy_name).read_text())

    def factory(name):
        rendezvous.wait(timeout=8)
        return reader(file), name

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


def test_evaluator_defaults_to_an_openrouter_model_from_another_vendor(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")      # Gemini direct timed out in real runs: not the default any more
    for k in ("EVAL_PROVIDER", "EVAL_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert _extractor_choice() == "agent"
    assert selected_model({}) == ("openrouter", "google/gemma-4-26b-a4b-it:free")
    monkeypatch.setenv("EVAL_PROVIDER", "gemini")
    assert selected_model({})[0] == "gemini"                # still selectable explicitly


def test_evaluator_fallbacks_skip_the_main_and_the_chosen_model(monkeypatch):
    from reviewer import evaluator as ev
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setenv("EVAL_FALLBACKS", "openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free,"
                                         "openrouter:google/gemma-4-26b-a4b-it:free,openrouter:nvidia/nemotron-3.5-super-vl:free")
    built = []
    monkeypatch.setattr(ev, "get_chat_model", lambda **kw: (built.append(kw["model"]) or object(), kw["model"]))
    out = ev._fallbacks(ev.model_identity("openrouter", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"),
                        ev.model_identity(*ev.EVAL_DEFAULT), "s")
    assert built == ["nvidia/nemotron-3.5-super-vl:free"] and len(out) == 1


def test_evaluator_switches_to_its_fallback_when_the_first_model_times_out(monkeypatch):
    monkeypatch.setenv("AUDIT", "off")
    from reviewer import evaluator as ev
    import httpx
    class Timeout(ScriptedChatModel):
        def _generate(self, *a, **k):
            raise httpx.ReadTimeout("read timed out")
        def _stream(self, *a, **k):
            raise httpx.ReadTimeout("read timed out")
    good = ScriptedChatModel(script=[
        AIMessage(id="g1", content="", tool_calls=[{"name": "record_requirements", "id": "c", "args": {"items": [
            {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
             "anchor": "Section 1", "quote": "$1,000,000 per occurrence"}]}}]),
        AIMessage(id="g2", content="", tool_calls=[{"name": "finish", "id": "f", "args": {"notes": "n"}}])])
    monkeypatch.setattr(ev, "selected_model", lambda cfg: ("openrouter", "google/gemma-4-26b-a4b-it:free"))
    monkeypatch.setattr(ev, "_fallbacks", lambda *a: [(good, "openrouter:nvidia/nemotron-3.5-super-vl:free")])
    monkeypatch.setattr(ev, "get_chat_model", lambda **kw: (Timeout(script=[]), "openrouter:google/gemma-4-26b-a4b-it:free"))
    from reviewer.parse import parse_sections
    res = ev.read(parse_sections("1. Keep general liability insurance with $1,000,000 per occurrence."),
                  AguiSink(lambda e: None), {"main_model_identity": "openrouter:nvidia/nemotron-main"})
    assert res["status"] == "available" and res["model"].endswith("nemotron-3.5-super-vl:free")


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


def test_multi_policy_carrier_checks_every_carrier_and_selects_line_policy():
    bundle = json.loads((ROOT / "samples" / "policy_lease_bundle.json").read_text())
    bundle[1]["carrier"]["admitted"] = False
    reqs = [limit(), Requirement(line="any", kind="admitted_carrier", source_text="licensed in the state",
                                 source_anchor="Section 1", confidence=.95)]
    findings = compare(reqs, parse_policy(bundle))
    assert findings[0].status == "met" and findings[1].status == "not_met"
    assert "WC-SAMPLE-2026" in findings[1].reason


def test_two_of_three_agreement_is_agree_but_a_lone_main_reading_is_a_conflict():
    cyber = lambda amount, quote="USD 3M each claim": Requirement(kind="coverage_limit", line="cyber",
        value={"amount": amount, "basis": "per_claim"}, source_text=quote, source_anchor="Paragraph 7", confidence=.9)
    policy = parse_policy(POLICY)
    _, live, _ = reconcile([cyber(3e6)], second([cyber(4e6)]), [cyber(3e6)], policy)
    assert live["counts"]["agree"] == 1 and "evaluator read it differently" in live["items"][0]["reason"]
    _, live, _ = reconcile([cyber(4e6)], second([cyber(3e6)]), [cyber(3e6)], policy)
    assert live["counts"]["conflict"] == 1                  # the main agent is the odd one out: a person checks


def test_line_only_difference_with_same_outcome_is_agree():
    from reviewer.crosscheck import reconcile
    from reviewer.schemas import Requirement
    import json, pathlib
    from reviewer.schemas import Policy
    policy = Policy.model_validate(json.loads((pathlib.Path(__file__).parents[2] / "samples/policy_rrg.json").read_text()))
    q = "Tenant's insurer shall waive all rights of subrogation against Landlord"
    def req(line):
        return Requirement(line=line, kind="waiver_of_subrogation", value={},
                           source_text=q, source_anchor="Section 14.2", confidence=0.9)
    _, info, _ = reconcile([req("general_liability")], {"status": "available", "requirements": [req("any")]},
                           [req("any")], policy)
    assert info["items"][0]["state"] == "AGREE"


def test_statutory_workers_comp_without_the_line_is_not_met():
    from reviewer.decisions import decide_requirement
    from reviewer.schemas import Requirement, Policy
    import json, pathlib
    root = pathlib.Path(__file__).parents[2] / "samples"
    r = Requirement(line="workers_comp", kind="other", value={"description": "workers' compensation as required by statute"},
                    source_text="workers' compensation as required by statute", source_anchor="Paragraph 5", confidence=0.9)
    d = decide_requirement(r, Policy.model_validate(json.loads((root / "policy_rrg.json").read_text())))
    assert (d.status, d.rule) == ("not_met", "R4.statutory")
    bundle = json.loads((root / "policy_lease_bundle.json").read_text())
    from reviewer.compare import check
    assert decide_requirement(r, [Policy.model_validate(p) for p in bundle] if isinstance(bundle, list) else Policy.model_validate(bundle)).status == "met"


def test_insight_cards_compute_the_numbers_from_the_policy():
    import json, pathlib
    from reviewer.insights import build
    from reviewer.compare import compare
    from reviewer.schemas import Requirement, Policy
    policy = Policy.model_validate(json.loads((pathlib.Path(__file__).parents[2] / "samples/policy_admitted.json").read_text()))
    reqs = [Requirement(line="general_liability", kind="coverage_limit", value={"amount": 2000000, "basis": "per_occurrence"},
                        source_text="$2,000,000 for each occurrence", source_anchor="Paragraph 3", confidence=0.9),
            Requirement(line="umbrella", kind="coverage_limit", value={"amount": 5000000, "basis": "per_occurrence"},
                        source_text="umbrella of $5,000,000", source_anchor="Paragraph 4", confidence=0.9),
            Requirement(line="general_liability", kind="waiver_of_subrogation", value={},
                        source_text="waive all rights of subrogation", source_anchor="Section 14.2", confidence=0.9)]
    cards = {c["id"]: c for c in build(reqs, compare(reqs, policy), policy)["cards"]}
    assert cards["verdict"]["verdict"] == "not_compliant" and cards["verdict"]["counts"]["not_met"] == 3
    assert (cards["gap-0"]["required"], cards["gap-0"]["actual"], cards["gap-0"]["shortfall"]) == (2e6, 1e6, 1e6)
    assert cards["missing-0"]["line"] == "Umbrella" and cards["exposure"]["shortfall_total"] == 6e6
    assert cards["endorsements"]["items"][0]["name"] == "Waiver of subrogation"


def test_a_floored_limit_recorded_as_other_is_checked_as_a_floor_and_joins_the_rules_row():
    import json, pathlib
    from reviewer.crosscheck import reconcile
    from reviewer.schemas import Requirement, Policy
    policy = Policy.model_validate(json.loads((pathlib.Path(__file__).parents[2] / "samples/policy_rrg.json").read_text()))
    q = "the cyber liability limit in Schedule 4 shall be increased to the greater of $5,000,000 or two times the annual fees."
    main = Requirement(line="cyber", kind="other", value={"description": "conditional cyber increase"}, source_text=q,
                       source_anchor="Section 12.2", confidence=0.8)
    rules = Requirement(line="cyber", kind="coverage_limit", value={"amount": 5e6, "basis": "per_claim", "floor": True},
                        source_text=q, source_anchor="Section 12.2", confidence=0.8)
    reqs, info, _ = reconcile([main], {"status": "unavailable", "requirements": []}, [rules], policy)
    assert len(info["items"]) == 1 and reqs[0].kind == "coverage_limit" and info["items"][0]["main"]["rule"] == "R4.floor"
