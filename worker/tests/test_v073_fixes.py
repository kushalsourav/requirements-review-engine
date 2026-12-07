"""v0.7.3: replays the v0.7.2 Nemotron DPA run that silently lost two aggregate limits, plus the
floor rule, dismissed items, the cross-check duplicate and the report agent."""
import json
from pathlib import Path

from langchain_core.messages import AIMessage

from reviewer.agent.harness import cross_check, run_agent
from reviewer.agent.models import ScriptedChatModel
from reviewer.agui import AguiSink
from reviewer.compare import compare
from reviewer.parse import parse_sections
from reviewer.pipeline import run_review
from reviewer.report import parse, write_report
from reviewer.schemas import Policy, Requirement

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
DPA = (SAMPLES / "enterprise_dpa_clause.txt").read_text()
ADMITTED = json.loads((SAMPLES / "policy_admitted.json").read_text())
SECTIONS = parse_sections(DPA)


def _call(i, name, args, text="..."):
    return AIMessage(id=f"m{i}", content=text, tool_calls=[{"name": name, "id": f"c{i}", "args": args}])


def _item(line, amount, basis, anchor, quote, kind="coverage_limit"):
    return {"line": line, "kind": kind, "amount": amount, "basis": basis, "anchor": anchor, "quote": quote}


# What Nemotron did on 2026-12-07: spliced quotes for both aggregates, then "fixed" the wrong items.
NEMOTRON_DPA = [
    _call(1, "record_requirements", {"items": [
        _item("tech_eo", 2000000, "per_claim", "Paragraph 5", "Professional / Technology E&O: USD 2M each claim"),
        _item("tech_eo", 2000000, "aggregate", "Paragraph 5", "Professional / Technology E&O: USD 2M annual aggregate"),
        _item("general_liability", 1000000, "per_occurrence", "Paragraph 6", "Commercial General Liability: USD 1M each occurrence"),
        _item("general_liability", 2000000, "aggregate", "Paragraph 6", "Commercial General Liability: USD 2M aggregate"),
        _item("cyber", 3000000, "per_claim", "Paragraph 7", "Cyber & Privacy Liability: USD 3M each claim"),
        {"line": "cyber", "kind": "other", "anchor": "Section 12.2", "description": "cyber limit: greater of $5M or 2x fees",
         "quote": "the cyber liability limit in Schedule 4 shall be increased to the greater of $5,000,000 or two times the annual fees"}]}),
    _call(2, "record_requirements", {"items": [      # resends the wrong two
        _item("tech_eo", 2000000, "per_claim", "Paragraph 5", "Professional / Technology E&O: USD 2M each claim / USD 2M annual aggregate"),
        _item("general_liability", 1000000, "per_occurrence", "Paragraph 6", "Commercial General Liability: USD 1M each occurrence / USD 2M aggregate")]}),
    _call(3, "finish", {"notes": "done"}),
    _call(4, "finish", {"notes": "done"}),
    _call(5, "finish", {"notes": "done, dropping"}),
]


def _results(events):
    return [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]


def test_rejection_names_the_item_and_gives_the_exact_words():
    events = []
    run_agent(ScriptedChatModel(script=NEMOTRON_DPA), "s", SECTIONS, Policy.model_validate(ADMITTED), AguiSink(events.append))
    first = _results(events)[0]
    assert 'item 2: REJECTED (tech_eo coverage_limit aggregate $2,000,000)' in first
    assert 'The section says "USD 2M annual aggregate": use exactly that' in first
    assert 'item 4: REJECTED (general_liability coverage_limit aggregate $2,000,000)' in first


def test_unfixed_rejections_are_listed_and_block_finish_once_and_are_not_lost():
    events = []
    out = run_agent(ScriptedChatModel(script=NEMOTRON_DPA), "s", SECTIONS, Policy.model_validate(ADMITTED),
                    AguiSink(events.append))
    res = _results(events)
    checklist = next(r for r in res if r.startswith("SELF-REVIEW"))
    assert "REJECTED AND NEVER FIXED" in checklist and "tech_eo coverage_limit aggregate $2,000,000 (Paragraph 5)" in checklist
    assert any(r.startswith("NOT FINISHED: these items were REJECTED") for r in res)
    assert out["stats"]["stop_reason"] == "finished" and len(out["stats"]["report"]["dropped_rejections"]) == 2
    # the safety net: the rules cross-check now reads "USD 2M annual aggregate" and adds both back for a person
    added = {(r.line, r.value.get("basis")) for r in out["requirements"] if r.origin == "cross_check"}
    assert {("tech_eo", "aggregate"), ("general_liability", "aggregate")} <= added


def test_cross_check_does_not_duplicate_what_the_agent_sent_to_a_person():
    other = Requirement(line="cyber", kind="other", value={"description": "greater of $5M or 2x fees"},
                        source_text="x", source_anchor="Section 12.2", confidence=0.8)
    assert not [m for m in cross_check(SECTIONS, [other]) if m.source_anchor == "Section 12.2"]
    gl = Requirement(line="general_liability", kind="additional_insured", value={}, source_text="x",
                     source_anchor="Section 12.2", confidence=0.8)
    assert not [m for m in cross_check(SECTIONS, [gl], flags=[{"anchor": "Section 12.2", "reason": "?", "requirement_ids": [0]}])
                if m.source_anchor == "Section 12.2"]
    # a flag without ids may be all the agent did there: the rules still add the $5M floor (for a person)
    assert [m.value for m in cross_check(SECTIONS, [], flags=[{"anchor": "Section 12.2", "reason": "?"}])
            if m.source_anchor == "Section 12.2"] == [{"amount": 5000000.0, "basis": "per_claim", "floor": True}]


def test_greater_of_is_a_floor_decided_by_code_when_the_policy_is_below_it():
    floor = Requirement(line="cyber", kind="coverage_limit", value={"amount": 5_000_000, "basis": "per_claim", "floor": True},
                        source_text="the greater of $5,000,000 or two times the annual fees", source_anchor="Section 12.2",
                        confidence=0.9)
    f = compare([floor], Policy.model_validate(ADMITTED), flags=[])[0]               # policy cyber $2M
    assert (f.status, f.rule) == ("not_met", "R4.floor")
    rich = json.loads(json.dumps(ADMITTED)); rich["coverages"][2]["per_occurrence"] = 6_000_000
    f = compare([floor], Policy.model_validate(rich), flags=[])[0]
    assert (f.status, f.rule) == ("needs_human", "R2.floor")                          # formula may ask for more


def test_agent_records_greater_of_as_a_floor():
    script = [_call(1, "record_requirements", {"items": [{"line": "cyber", "kind": "coverage_limit", "amount": 5000000,
              "anchor": "Section 12.2", "quote": "increased to the greater of $5,000,000 or two times the annual fees"}]}),
              _call(2, "finish", {"notes": "n"}), _call(3, "finish", {"notes": "n"})]
    out = run_agent(ScriptedChatModel(script=script), "s", SECTIONS, Policy.model_validate(ADMITTED), AguiSink(lambda e: None))
    assert out["requirements"][0].value == {"amount": 5000000.0, "basis": "per_claim", "floor": True}


def test_dismissed_items_are_not_counted_as_met():
    from reviewer.pipeline import _summarize
    from reviewer.schemas import Finding
    st = {"requirements": [], "findings": [Finding(requirement_index=0, status="met", reason="r", rule="R4.limit"),
                                           Finding(requirement_index=1, status="dismissed", reason="r", rule="R0.human")]}
    out = _summarize(st, {"configurable": {}})
    assert out["summary"]["met"] == 1 and out["summary"]["dismissed"] == 1 and out["summary"]["total"] == 1


def test_report_template_and_model_parsing():
    rows = [{"status": "not_met", "rule": "R4.limit", "what": "Cyber $3,000,000 per claim", "anchor": "Paragraph 7",
             "quote": "USD 3M each claim", "reason": "Cyber per claim limit $2,000,000 is below required $3,000,000."},
            {"status": "needs_human", "rule": "R0.human", "what": "3-year tail", "anchor": "Section 12.1", "quote": "q",
             "reason": "Decided by reviewer."}]
    rep = write_report(rows, {"met": 5, "not_met": 1, "needs_human": 1}, {})
    assert rep["source"].startswith("template") and rep["gaps"] and rep["open"] and "Please arrange" in rep["email"]
    text = "SUMMARY:\nNot compliant.\nGAPS:\n- Cyber: raise to $3M\nOPEN:\n- none\nEMAIL:\nHi, please raise cyber to $3M."
    model = ScriptedChatModel(script=[AIMessage(id="r", content=text)])
    rep = write_report(rows, {}, {"report_model_factory": lambda: (model, "scripted")})
    assert rep["source"] == "scripted" and rep["gaps"] == ["Cyber: raise to $3M"] and rep["open"] == []
    assert parse("no labels at all")["summary"] == "no labels at all"


def test_report_runs_after_the_decisions_in_the_pipeline():
    out = run_review(DPA, ADMITTED)                  # rules extractor, no model: template report
    assert out["report"]["counts_from"] == "code" and out["report"]["summary"].startswith(f"{out['summary']['met']} met")
