from langchain_core.messages import AIMessage

from reviewer.agent.models import ScriptedChatModel
from reviewer.evaluate import GOLD, RULES, SAMPLES, load_cases, run_case
from reviewer.report import parse, template, write_report


def test_report_parses_fences_and_uses_template_for_blank_email(monkeypatch):
    monkeypatch.setenv("REPORT", "on")
    report = "```text\n**SUMMARY:** Model summary.\nGAPS:\n- A gap\nOPEN:\n- none\nEMAIL:\nHi there.\n```"
    out = parse(report)
    assert out == {"summary": "Model summary.", "gaps": ["A gap"], "open": [], "email": "Hi there."}
    content = "SUMMARY:\nA summary.\nEMAIL:\n```text\n\n```"
    model = ScriptedChatModel(script=[AIMessage(content=content)])
    out = write_report([], {"met": 1}, {"report_model_factory": lambda: (model, "reporter")})
    assert out["summary"] == "A summary."
    assert out["email"] == template([], {"met": 1})["email"]


def test_gold_evaluation_scores_missed_requirements_and_review_routing():
    version, cases = load_cases(GOLD, SAMPLES)
    assert version.startswith("gold-v1:") and len(cases) == 11
    case = cases["dpa-admitted"]
    metrics, details = run_case(case, RULES)
    assert metrics["matched"] == metrics["verdict_correct"] == 8
    assert metrics["gold"] == 9 and metrics["human_expected"] == 1 and metrics["human_routed"] == 0
    assert details["missing"] == ["tail"]
    assert metrics["steps"] == metrics["tokens"] == metrics["cost_usd"] == 0
    assert details["signature"] == run_case(case, RULES)[1]["signature"]
