"""Every branch of the decision tree, one row each. If a rule changes, exactly one row should fail."""
import json
from pathlib import Path

import pytest

from reviewer.decisions import Decision, decide_requirement, decide_review
from reviewer.schemas import Policy, Requirement

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
RRG = Policy.model_validate(json.loads((SAMPLES / "policy_rrg.json").read_text()))
ADM = Policy.model_validate(json.loads((SAMPLES / "policy_admitted.json").read_text()))


def R(**kw) -> Requirement:
    base = {"line": "general_liability", "kind": "coverage_limit", "value": {"amount": 1_000_000, "basis": "per_occurrence"},
            "source_text": "q", "source_anchor": "Section 9.1", "confidence": 0.95}
    return Requirement(**{**base, **kw})


CASES = [
    # name,                       requirement,                                                         policy, flags,            human,                                     status,        rule
    ("human decides",             R(),                                                                 RRG, set(),            {"decision": "not_met", "note": "x"},     "not_met",     "R0.human"),
    ("human: not a requirement",  R(),                                                                 RRG, set(),            {"decision": "not_a_requirement"},       "dismissed",   "R0.human"),
    ("cross-check miss",          R(origin="cross_check", confidence=0.5),                             RRG, set(),            None,                                      "needs_human", "R1.cross_check"),
    ("unrepresentable",           R(kind="other", line="workers_comp", value={"description": "statutory WC"}), RRG, set(), None,                                     "needs_human", "R2.other"),
    ("flagged section",           R(),                                                                 RRG, {"Section 9.1"},  None,                                      "needs_human", "R2.flag"),
    ("low confidence",            R(confidence=0.5),                                                   RRG, set(),            None,                                      "needs_human", "R3.confidence"),
    ("limit met",                 R(),                                                                 RRG, set(),            None,                                      "met",         "R4.limit"),
    ("limit too low",             R(line="tech_eo", value={"amount": 3_000_000, "basis": "per_claim"}), RRG, set(),           None,                                      "not_met",     "R4.limit"),
    ("line missing",              R(line="dno"),                                                       RRG, set(),            None,                                      "not_met",     "R4.missing_line"),
    ("endorsement missing",       R(kind="primary_noncontributory", value={}),                         RRG, set(),            None,                                      "not_met",     "R4.endorsement"),
    ("unrated carrier",           R(line="any", kind="carrier_rating", value={"min_rating": "A-"}),    RRG, set(),            None,                                      "not_met",     "R4.rating"),
    ("rating below",              R(line="any", kind="carrier_rating", value={"min_rating": "A"}),     ADM, set(),            None,                                      "not_met",     "R4.rating"),
    ("RRG not admitted",          R(line="any", kind="admitted_carrier", value={}),                    RRG, set(),            None,                                      "not_met",     "R4.admitted"),
    ("notice met",                R(line="any", kind="notice_of_cancellation", value={"days": 30}),    RRG, set(),            None,                                      "met",         "R4.notice"),
    ("policy lacks the field",    R(line="any", kind="notice_of_cancellation", value={"days": 30}),
                                  RRG.model_copy(update={"notice_of_cancellation_days": None}),         set(),                 None,                                      "needs_human", "R4.no_data"),
]


@pytest.mark.parametrize("name,req,policy,flags,human,status,rule", CASES, ids=[c[0] for c in CASES])
def test_requirement_rules(name, req, policy, flags, human, status, rule):
    d = decide_requirement(req, policy, flags, human)
    assert (d.status, d.rule) == (status, rule), d.reason


def test_rule_order_human_beats_everything():
    d = decide_requirement(R(origin="cross_check", confidence=0.1), RRG, {"Section 9.1"}, {"decision": "met"})
    assert d.rule == "R0.human"


@pytest.mark.parametrize("decisions,count,flags,expected", [
    ([Decision("met", "", "R4.limit")], 1, [], "completed"),                                   # V3
    ([Decision("met", "", "R4.limit"), Decision("needs_human", "", "R3.confidence")], 2, [], "needs_human"),  # V1
    ([Decision("met", "", "R4.limit")], 1, [{"anchor": "x", "reason": "y"}], "needs_human"),   # V1 (flag)
    ([], 0, [], "needs_human"),                                                                 # V2
])
def test_review_rules(decisions, count, flags, expected):
    assert decide_review(decisions, count, flags)[0] == expected


def test_asks_human_only_for_things_a_reviewer_can_settle():
    assert Decision("needs_human", "", "R2.other").asks_human
    assert not Decision("not_met", "", "R4.limit").asks_human
