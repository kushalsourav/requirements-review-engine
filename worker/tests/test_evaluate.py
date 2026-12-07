from langchain_core.messages import AIMessage

from reviewer.agent.models import ScriptedChatModel
import json
from pathlib import Path
from reviewer.eval import _predictions
from reviewer.eval_metrics import score
from reviewer.pipeline import run_review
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
    root = Path(__file__).resolve().parents[2]
    assert len(list((root / "evals" / "gold").glob("*.json"))) >= 11
    case = json.loads((root / "evals" / "gold" / "dpa_admitted.json").read_text())
    policy = json.loads((root / "samples" / case["policy"]).read_text())
    result = run_review((root / "samples" / case["contract"]).read_text(), policy)
    predicted = _predictions(result["requirements"], result["findings"])
    metrics, details = score(case["expected"], predicted)
    assert metrics["counts"]["matched"] == metrics["counts"]["correct"] == 8
    assert metrics["counts"]["gold"] == 9 and metrics["confusion"]["needs_human"]["missing"] == 1
    assert [row["gold"]["id"] for row in details["items"] if row["predicted"] is None] == ["tail"]
