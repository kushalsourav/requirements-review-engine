"""v0.7.1: fixes from the real Nemotron run on the sample MSA (flags on every item, a looping
self-review, a misleading 'attempt failed', 0 tokens) and the carrier-detail checks."""
import json
from pathlib import Path

from ag_ui.core import EventType, RunErrorEvent
from langchain_core.messages import AIMessage

from reviewer.agent.harness import run_agent
from reviewer.agent.models import ScriptedChatModel
from reviewer.agui import AguiSink
from reviewer.compare import check, compare
from reviewer.parse import parse_sections
from reviewer.schemas import Policy, Requirement

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
CONTRACT = (SAMPLES / "msa_insurance_clause.txt").read_text()
RRG = json.loads((SAMPLES / "policy_rrg.json").read_text())
SECTIONS = parse_sections(CONTRACT)


def _policy(**carrier) -> Policy:
    base = {"policy_number": "P-1", "carrier": {"name": "Acme Insurance Co", "am_best_rating": "A", "admitted": True},
            "coverages": [{"line": "general_liability", "per_occurrence": 1_000_000, "aggregate": 2_000_000}]}
    base["carrier"].update(carrier)
    return Policy.model_validate(base)


def _req(kind, value, quote="x", anchor="Section 9.4"):
    return Requirement(line="any", kind=kind, value=value, source_text=quote, source_anchor=anchor, confidence=0.9)


# ---------- flags apply to the requirements they name, not the whole section ----------
def test_flag_with_ids_only_affects_those_requirements():
    gl = [Requirement(line="general_liability", kind="coverage_limit", value={"amount": 1_000_000, "basis": "per_occurrence"},
                      source_text="a", source_anchor="Section 9.1", confidence=0.9),
          Requirement(line="general_liability", kind="additional_insured", value={}, source_text="b",
                      source_anchor="Section 9.1", confidence=0.9)]
    out = compare(gl, _policy(), flags=[{"anchor": "Section 9.1", "reason": "?", "requirement_ids": [1]}])
    assert [f.rule for f in out] == ["R4.limit", "R2.flag"]
    out = compare(gl, _policy(), flags=[{"anchor": "Section 9.1", "reason": "?"}])      # no ids: whole section
    assert [f.rule for f in out] == ["R2.flag", "R2.flag"]


# ---------- carrier details ----------
def test_size_class():
    req = _req("carrier_rating", {"min_rating": "A-", "min_size": "VII"})
    assert check(req, _policy(am_best_rating="A VIII"))[0] == "met"
    assert check(req, _policy(am_best_rating="A-", am_best_size="VI"))[0] == "not_met"
    assert check(req, _policy(am_best_rating="A"))[0] == "needs_human"          # size not in the policy data
    assert check(req, _policy(am_best_rating="B++ X"))[0] == "not_met"           # the letter fails first


def test_admitted_state_and_rrg_ban():
    ny = _req("admitted_carrier", {"state": "NY"})
    assert check(ny, _policy(admitted_states=["NY", "NJ"]))[0] == "met"
    assert check(ny, _policy(admitted_states=["NJ"]))[0] == "not_met"
    assert check(ny, _policy())[0] == "needs_human"
    assert check(ny, _policy(admitted=False))[0] == "not_met"
    ban = _req("admitted_carrier", {"no_rrg": True})
    assert check(ban, Policy.model_validate(RRG))[0] == "not_met"               # inferred from the carrier name
    assert check(ban, _policy())[0] == "met"


def test_rrg_ban_recorded_as_other_is_still_checked_by_code():
    other = _req("other", {"description": "risk retention groups are not acceptable"},
                 quote="Policies issued by risk retention groups are not acceptable")
    f = compare([other], Policy.model_validate(RRG), flags=[])[0]
    assert (f.status, f.rule) == ("not_met", "R4.admitted")


def test_agent_tool_reads_size_and_state():
    script = [AIMessage(id="m1", content="Recording 9.4.", tool_calls=[{"name": "record_requirements", "id": "c1", "args": {"items": [
        {"line": "any", "kind": "carrier_rating", "min_rating": "A-", "anchor": "Section 9.4",
         "quote": "A.M. Best rating of A- VII or better"},
        {"line": "any", "kind": "admitted_carrier", "anchor": "Section 9.4",
         "quote": "insurers admitted to do business in the State of New York"},
        {"line": "any", "kind": "admitted_carrier", "anchor": "Section 9.4",
         "quote": "Policies issued by risk retention groups are not acceptable"}]}}]),
        AIMessage(id="m2", content="Done.", tool_calls=[{"name": "finish", "id": "f", "args": {"notes": "n"}}])]
    out = run_agent(ScriptedChatModel(script=script), "s", SECTIONS, Policy.model_validate(RRG), AguiSink(lambda e: None))
    assert [r.value for r in out["requirements"][:3]] == [{"min_rating": "A-", "min_size": "VII"}, {"state": "NY"}, {"no_rrg": True}]


# ---------- harness ----------
def test_looping_self_review_is_cut_and_results_kept():
    loop = "Now check for any missing additional insured within any line. Already captured.\n" * 60
    script = [
        AIMessage(id="m1", content="Recording.", tool_calls=[{"name": "record_requirements", "id": "c1", "args": {"items": [
            {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
             "anchor": "Section 9.1", "quote": "$1,000,000 per occurrence"}]}}]),
        AIMessage(id="m2", content="Finishing.", tool_calls=[{"name": "finish", "id": "f1", "args": {"notes": "draft"}}]),
        AIMessage(id="m3", content="", additional_kwargs={"reasoning_content": loop},
                  tool_calls=[{"name": "finish", "id": "f2", "args": {"notes": "never reached"}}]),
    ]
    events = []
    out = run_agent(ScriptedChatModel(script=script), "s", SECTIONS, Policy.model_validate(RRG), AguiSink(events.append))
    rep = [e for e in events if e.get("name") == "harness.repetition"]
    assert rep and rep[0]["value"]["during_self_review"] is True
    assert out["stats"]["stop_reason"] == "finished" and out["stats"]["requirements"] == 1


def test_inner_run_error_is_not_forwarded_as_the_jobs_error():
    sent = []
    AguiSink(sent.append).forward(RunErrorEvent(type=EventType.RUN_ERROR, message="model call took longer than 120s"))
    assert sent == []


def test_check_tool_is_not_given_to_the_agent():
    from reviewer.agent.tools import ToolContext, build_tools
    names = {t.name for t in build_tools(ToolContext(sections=SECTIONS, policy=Policy.model_validate(RRG)))}
    assert "check_requirements" not in names and "flag_for_human" in names
