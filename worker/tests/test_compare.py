import json
from pathlib import Path

import pytest

from reviewer.compare import compare, rating_meets
from reviewer.pipeline import run_review
from reviewer.schemas import Policy, Requirement

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def _policy(**overrides) -> Policy:
    base = json.loads((SAMPLES / "policy_admitted.json").read_text())
    base.update(overrides)
    return Policy.model_validate(base)


def _req(**kw) -> Requirement:
    kw.setdefault("source_text", "x")
    kw.setdefault("source_anchor", "Section 1")
    kw.setdefault("confidence", 0.95)
    return Requirement(**kw)


def test_limit_met_and_not_met():
    p = _policy()
    ok, low = compare([
        _req(line="general_liability", kind="coverage_limit", value={"amount": 1_000_000, "basis": "per_occurrence"}),
        _req(line="cyber", kind="coverage_limit", value={"amount": 5_000_000, "basis": "per_occurrence"}),
    ], p)
    assert ok.status == "met"
    assert low.status == "not_met" and "below required" in low.reason


def test_missing_line_is_not_met():
    [f] = compare([_req(line="dno", kind="coverage_limit", value={"amount": 1, "basis": "aggregate"})], _policy())
    assert f.status == "not_met" and "no D&O coverage" in f.reason


def test_unrated_carrier_fails_rating():
    p = _policy(carrier={"name": "RRG", "am_best_rating": None, "admitted": False})
    rating, admitted = compare([
        _req(line="any", kind="carrier_rating", value={"min_rating": "A-"}),
        _req(line="any", kind="admitted_carrier"),
    ], p)
    assert rating.status == "not_met" and "unrated" in rating.reason
    assert admitted.status == "not_met"


@pytest.mark.parametrize("actual,minimum,expected", [
    ("A", "A-", True), ("A-", "A-", True), ("B++", "A-", False), ("A++", "A", True),
])
def test_rating_order(actual, minimum, expected):
    assert rating_meets(actual, minimum) is expected


def test_low_confidence_goes_to_human_even_if_rule_passes():
    [f] = compare([_req(line="general_liability", kind="coverage_limit",
                        value={"amount": 1, "basis": "per_occurrence"}, confidence=0.5)], _policy())
    assert f.status == "needs_human" and "Low extraction confidence" in f.reason


def test_missing_endorsement():
    [f] = compare([_req(line="general_liability", kind="waiver_of_subrogation")], _policy())
    assert f.status == "not_met"


def test_pipeline_on_sample_rrg_policy():
    contract = (SAMPLES / "msa_insurance_clause.txt").read_text()
    policy = json.loads((SAMPLES / "policy_rrg.json").read_text())
    out = run_review(contract, policy)
    by_kind = {(r.line, r.kind, r.value.get("basis")): f
               for r, f in zip(out["requirements"], out["findings"])}

    assert by_kind[("general_liability", "coverage_limit", "per_occurrence")].status == "met"
    assert by_kind[("general_liability", "coverage_limit", "aggregate")].status == "met"
    assert by_kind[("tech_eo", "coverage_limit", "per_claim")].status == "not_met"        # 2M < 3M
    assert by_kind[("general_liability", "primary_noncontributory", None)].status == "not_met"
    assert by_kind[("any", "carrier_rating", None)].status == "not_met"                  # RRG unrated
    assert by_kind[("any", "admitted_carrier", None)].status == "not_met"
    assert by_kind[("any", "notice_of_cancellation", None)].status == "met"
    # every finding cites the contract section it came from
    assert all(r.source_anchor.startswith("Section 9") for r in out["requirements"])


def test_pipeline_flags_empty_contract_for_human():
    out = run_review("This agreement covers software licensing only. No other terms apply here.",
                     json.loads((SAMPLES / "policy_admitted.json").read_text()))
    assert out["status"] == "needs_human"
