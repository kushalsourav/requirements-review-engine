"""Typed contracts shared by every pipeline step.

The extractor (rules today, LLM on Day 2) must emit `Requirement` objects;
the comparator only ever sees these types, so swapping the extractor
cannot change how decisions are made.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, TypeAdapter

SCHEMA_VERSION = "1"

Line = Literal[
    "general_liability", "tech_eo", "cyber", "dno", "epl",
    "auto", "workers_comp", "umbrella", "any",
]
Kind = Literal[
    "coverage_limit",
    "additional_insured",
    "waiver_of_subrogation",
    "primary_noncontributory",
    "carrier_rating",
    "admitted_carrier",
    "notice_of_cancellation",
    "other",                    # a requirement the schema can't express; always goes to a human
]
Status = Literal["met", "not_met", "needs_human", "dismissed"]     # dismissed = a reviewer said "not a requirement"


class Section(BaseModel):
    anchor: str          # e.g. "Section 9.1" or "Paragraph 4"
    text: str


class Requirement(BaseModel):
    line: Line
    kind: Kind
    # {"amount", "basis": per_occurrence|per_claim|aggregate} | {"min_rating"} | {"days"}
    value: dict = Field(default_factory=dict)
    source_text: str
    source_anchor: str
    confidence: float = Field(ge=0.0, le=1.0)
    origin: Literal["extractor", "cross_check", "audit"] = "extractor"   # cross_check = found by rules, missed by the agent


class Carrier(BaseModel):
    name: str
    am_best_rating: Optional[str] = None            # "A-" or "A- VIII" (letter + financial size class)
    am_best_size: Optional[str] = None              # "VIII"; may also come inside am_best_rating
    admitted: bool
    admitted_states: Optional[list[str]] = None     # ["NY", "NJ"]; None = not in the policy data
    risk_retention_group: Optional[bool] = None     # None = infer from the carrier name


class Coverage(BaseModel):
    line: str
    per_occurrence: Optional[float] = None
    per_claim: Optional[float] = None   # claims-made lines (E&O, cyber, D&O); falls back to per_occurrence
    aggregate: Optional[float] = None
    statutory: Optional[bool] = None  # explicit coverage at the statutory workers’ compensation limits
    form: Optional[str] = None
    endorsements: list[str] = Field(default_factory=list)


class Policy(BaseModel):
    policy_number: str
    carrier: Carrier
    notice_of_cancellation_days: Optional[int] = None
    coverages: list[Coverage]


PolicyInput = Policy | list[Policy]
_POLICY_INPUT = TypeAdapter(PolicyInput)


def parse_policy(raw: dict | list[dict]) -> PolicyInput:
    result = _POLICY_INPUT.validate_python(raw)
    if result == []:
        raise ValueError("at least one policy is required")
    return result


def policies(value: PolicyInput) -> list[Policy]:
    return value if isinstance(value, list) else [value]


def dump_policy(value: PolicyInput):
    return _POLICY_INPUT.dump_python(value, mode="json")


class Finding(BaseModel):
    requirement_index: int
    status: Status
    reason: str
    rule: str = "R4"
    policy_citation: Optional[str] = None
    actual_label: Optional[str] = None
