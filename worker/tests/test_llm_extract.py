import json
from pathlib import Path

from reviewer.extract_llm import extract_requirements_llm
from reviewer.parse import parse_sections
from reviewer.pipeline import run_review

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
CONTRACT = (SAMPLES / "msa_insurance_clause.txt").read_text()
POLICY = json.loads((SAMPLES / "policy_rrg.json").read_text())


class FakeLLM:
    name = "fake:test"

    def __init__(self, items):
        self.items = items

    def complete_json(self, system, user):
        assert "[Section 9.2]" in user  # sections are sent with anchors
        return {"requirements": self.items}


GOOD = {"line": "tech_eo", "kind": "coverage_limit", "value": {"amount": 3000000, "basis": "per_claim"},
        "source_anchor": "Section 9.2", "source_quote": "not less than $3,000,000 per claim", "confidence": 0.95}


def test_grounded_quote_keeps_confidence():
    reqs, stats = extract_requirements_llm(parse_sections(CONTRACT), FakeLLM([GOOD]))
    assert stats["ungrounded"] == 0 and reqs[0].confidence == 0.95


def test_invented_quote_is_forced_to_human():
    fake = dict(GOOD, source_quote="limits of not less than $1,000,000 per claim")  # not in the contract
    out = run_review(CONTRACT, POLICY, llm_factory=lambda: FakeLLM([fake]))
    assert out["findings"][0].status == "needs_human"
    assert out["extract_stats"]["ungrounded"] == 1


def test_wrong_anchor_is_repaired_from_quote():
    fake = dict(GOOD, source_anchor="Section 9.5")
    reqs, _ = extract_requirements_llm(parse_sections(CONTRACT), FakeLLM([fake]))
    assert reqs[0].source_anchor == "Section 9.2" and reqs[0].confidence == 0.95


def test_unknown_kind_is_dropped_and_counted():
    reqs, stats = extract_requirements_llm(parse_sections(CONTRACT),
                                           FakeLLM([GOOD, dict(GOOD, kind="pet_insurance")]))
    assert len(reqs) == 1 and stats["invalid"] == 1


def test_llm_outage_falls_back_to_rules():
    def broken():
        raise RuntimeError("provider down")
    events = []
    out = run_review(CONTRACT, POLICY, emit=lambda stage, **kw: events.append((stage, kw.get("status", "ok"))),
                     llm_factory=broken)
    assert out["extractor"] == "rules (LLM fallback)" and len(out["findings"]) == 11
    assert ("extract", "warn") in events


def test_events_cover_every_stage():
    events = []
    run_review(CONTRACT, POLICY, emit=lambda stage, **kw: events.append(stage))
    assert events[0] == "parse" and set(events[1:3]) == {"extract", "evaluator"}
    assert events[3:] == ["ground", "compare", "crosscheck", "audit", "gate", "review", "summarize", "report", "judge"]
