"""The decision tree: every verdict the engine reaches, in one place, each tagged with a rule id.

    For each requirement (first rule that applies wins):
      R0.human        a reviewer decided it (after the human-review pause)          → their verdict
      R1.cross_check  found by the rules cross-check, missed by the agent            → needs_human
      R1.audit        found by the audit model after extraction, quote verified      → needs_human
      R2.other        a requirement the schema can't express (kind "other")          → needs_human
      R2.floor        "the greater of $X or a formula", policy at or above $X         → needs_human
      R2.flag         the agent flagged its section as conditional / ambiguous       → needs_human
      R3.confidence   extraction confidence below the threshold                      → needs_human
      R4.floor        "the greater of $X or a formula", policy below $X               → not_met
      R4.*            deterministic check against the policy                         → met | not_met | needs_human
                      R4.limit · R4.endorsement · R4.rating · R4.admitted · R4.notice · R4.missing_line
                      R4.no_data (the policy lacks the field needed to decide)

    For the review:
      V1  any requirement needs a human, or any flag        → needs_human
      V2  nothing was extracted                             → needs_human ("no insurance requirements detected")
      V4  the agent failed, only rules extracted, no audit  → needs_human (the list may be incomplete)
      V3  otherwise                                         → completed

    Run-level decisions (fallback, retries, budgets) live in the agent harness; they decide *how*
    evidence is gathered. This module decides *what the evidence means*, and never calls a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .schemas import PolicyInput, Requirement

CONFIDENCE_THRESHOLD = 0.75

SHADOW_RULES = {"POSSIBLE_MISS": "R1.shadow", "POSSIBLE_EXTRA": "R1.extra", "CONFLICT": "R1.conflict"}

HUMAN_REVIEW_RULES = {*SHADOW_RULES.values(), "R4.statutory", "R1.cross_check", "R1.audit", "R2.other", "R2.flag", "R2.floor", "R3.confidence"}


@dataclass(frozen=True)
class Decision:
    status: str                 # met | not_met | needs_human
    reason: str
    rule: str
    policy_citation: Optional[str] = None

    @property
    def asks_human(self) -> bool:
        """True when a reviewer could settle this (the human-review pause shows these)."""
        return self.status == "needs_human" and (self.rule in HUMAN_REVIEW_RULES or self.rule == "R4.no_data")


def _policy_rule(req: Requirement, status: str) -> str:
    if status == "needs_human":
        return "R4.no_data"
    return {
        "coverage_limit": "R4.limit", "additional_insured": "R4.endorsement", "waiver_of_subrogation": "R4.endorsement",
        "primary_noncontributory": "R4.endorsement", "carrier_rating": "R4.rating", "admitted_carrier": "R4.admitted",
        "notice_of_cancellation": "R4.notice",
    }.get(req.kind, "R4.other")


def decide_requirement(req: Requirement, policy: PolicyInput, flagged_anchors: set[str] | frozenset = frozenset(),
                       human: Optional[dict] = None, flagged: Optional[bool] = None,
                       shadow: Optional[dict] = None) -> Decision:
    """`flagged` (when given) says whether a flag names this requirement; otherwise a flag on its
    section counts (flags without requirement ids)."""
    from .carrier_rules import bans_rrg, normalize_carrier_requirement
    from .compare import check, is_statutory

    if human:
        verdict = human["decision"]
        note = f" Note: {human['note']}" if human.get("note") else ""
        if verdict == "not_a_requirement":
            return Decision("dismissed", f"Reviewer: not a requirement; left out of the counts.{note}", "R0.human")
        # Keep what the code found next to the reviewer's decision, so reports and the findings table
        # still say why ("policy has $2,000,000"), not only who decided.
        req = normalize_carrier_requirement(req)
        try:
            _, found, cite = check(req, policy) if req.kind != "other" or is_statutory(req) else (None, "", None)
        except Exception:  # noqa: BLE001 — the reviewer's decision stands even if the check can't run
            found, cite = "", None
        return Decision(verdict, f"Decided by reviewer.{note}" + (f" Code check: {found}" if found else ""),
                        "R0.human", cite)

    req = normalize_carrier_requirement(req)
    if shadow and shadow["state"] in SHADOW_RULES:
        return Decision("needs_human", shadow["reason"], SHADOW_RULES[shadow["state"]])
    statutory = is_statutory(req)
    status, reason, citation = check(req, policy) if req.kind != "other" or statutory else ("needs_human", "", None)
    if statutory and req.origin not in ("audit", "cross_check"):
        # statutory workers' comp is checkable: missing line → not met, flag present → met/not met,
        # flag unknown → a person checks the policy (never the generic "can't check" R2.other)
        return Decision(status, reason, "R4.statutory", citation)
    if status == "not_met" and "has no" in reason and "coverage" in reason and req.kind == "coverage_limit":
        rule = "R4.missing_line"
    else:
        rule = _policy_rule(req, status)

    if req.origin == "audit":
        return Decision("needs_human", f"Missed by the extractor; found by the audit model (its quote is verified). "
                                       f"Rule result was '{status}': {reason}", "R1.audit", citation)
    if req.origin == "cross_check":
        return Decision("needs_human", f"Missed by the agent; found by the rules cross-check. Rule result was '{status}': {reason}",
                        "R1.cross_check", citation)
    if req.kind == "other" and (bans_rrg(req.source_text) or bans_rrg(req.value.get("description", ""))):
        req = req.model_copy(update={"kind": "admitted_carrier", "value": {"no_rrg": True}})
        status, reason, citation = check(req, policy)
        rule = "R4.admitted"
    if req.kind == "other":
        what = req.value.get("description") or req.source_text
        return Decision("needs_human", f"Requirement the engine can't check automatically: {what}", "R2.other", None)
    if req.kind == "coverage_limit" and req.value.get("floor"):
        # "the greater of $5M or 2x fees": below the floor is a certain fail; at or above it only a
        # person can say whether the formula asks for more
        if status == "not_met":
            return Decision("not_met", f"{reason} The contract's floor alone already fails (\"greater of\" a formula).",
                            "R4.floor", citation)
        if status == "met":
            return Decision("needs_human", f"{reason} The contract asks for the greater of this and a formula; "
                                           "a person must check the formula's amount.", "R2.floor", citation)
    if (flagged if flagged is not None else req.source_anchor in flagged_anchors):
        return Decision("needs_human", f"The agent flagged {req.source_anchor} as conditional or ambiguous. Rule result was '{status}': {reason}",
                        "R2.flag", citation)
    if req.confidence < CONFIDENCE_THRESHOLD and status != "needs_human":
        return Decision("needs_human", f"Low extraction confidence ({req.confidence:.2f}); rule result was '{status}': {reason}",
                        "R3.confidence", citation)
    return Decision(status, reason, rule, citation)


def flagged_indexes(requirements: list[Requirement], flags: list[dict]) -> set[int]:
    """Which requirements a flag applies to: the ids it names, or (no ids) everything in its section."""
    out: set[int] = set()
    for f in flags or []:
        ids = f.get("requirement_ids")
        if ids:
            out.update(i for i in ids if 0 <= i < len(requirements))
        else:
            out.update(i for i, r in enumerate(requirements) if r.source_anchor == f.get("anchor"))
    return out


def decide_review(decisions: list[Decision], requirement_count: int, flags: list[dict],
                  unchecked_fallback: bool = False) -> tuple[str, Optional[str]]:
    """Returns (status, note). unchecked_fallback: the agent failed, only the rules extractor ran, and
    no audit checked its list."""
    if requirement_count == 0:
        return "needs_human", "no insurance requirements detected"                     # V2
    if unchecked_fallback:
        return "needs_human", ("the agent failed and only the rules extractor ran; it may have missed "
                               "requirements")                                         # V4
    if flags or any(d.status == "needs_human" for d in decisions):
        return "needs_human", None                                                     # V1
    return "completed", None                                                           # V3
