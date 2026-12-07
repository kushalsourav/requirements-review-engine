import json

from reviewer.agent.tools import ToolContext, build_tools
from reviewer.parse import parse_sections
from reviewer.schemas import parse_policy


def test_live_record_and_check_return_the_same_id_with_verified_evidence():
    quote = "General liability of $1,000,000 per occurrence"
    anchor = "Section 1"
    updates = []
    policy = parse_policy({
        "policy_number": "TEST",
        "carrier": {"name": "Example Insurance", "admitted": True},
        "coverages": [{"line": "general_liability", "per_occurrence": 500_000}],
    })
    ctx = ToolContext(parse_sections(f"1. {quote}."), policy, structured=True,
                      publish=lambda path, value: updates.append((path, value)))
    tools = {tool.name: tool for tool in build_tools(ctx)}
    args = {"line": "general_liability", "kind": "coverage_limit", "basis": "per_occurrence",
            "amount": 1_000_000, "anchor": anchor, "quote": quote}
    rejection = json.loads(tools["record_requirement"].invoke({**args, "quote": "fabricated"}))
    assert not rejection["recorded"]
    recorded = json.loads(tools["record_requirement"].invoke(args))["recorded"][0]
    assert recorded["id"] == "req-1"
    assert recorded["contract_citation"] == {"anchor": anchor, "text": quote}
    assert json.loads(tools["check_requirements"].invoke({"requirement_ids": ["req-9"]}))["results"] == []
    checked = json.loads(tools["check_requirements"].invoke({"requirement_ids": [recorded["id"]]}))["results"][0]
    assert (checked["id"], checked["status"], checked["actual_label"]) == ("req-1", "not_met", "$500,000")
    assert updates[-1] == ("/requirements/req-1", checked)
    assert ctx.grounding == {"checked": 2, "verified": 1, "ungrounded": 1}


def test_blind_evaluator_has_no_policy_check_tool():
    ctx = ToolContext([], None, structured=True)
    assert "check_requirements" not in {tool.name for tool in build_tools(ctx)}
