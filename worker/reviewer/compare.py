"""Deterministic comparison: plain code decides met / not_met / needs_human.

The LLM never makes the compliance call. It only reads the contract;
this module checks each extracted requirement against the policy.
"""
from __future__ import annotations

import re

from .schemas import Coverage, Finding, Policy, PolicyInput, Requirement, policies

from .decisions import CONFIDENCE_THRESHOLD  # noqa: F401  (single source of truth)

# A.M. Best financial strength ratings, best first
AM_BEST_ORDER = ["A++", "A+", "A", "A-", "B++", "B+", "B", "B-", "C++", "C+", "C", "C-", "D"]

LINE_LABELS = {
    "general_liability": "General Liability", "tech_eo": "Tech E&O", "cyber": "Cyber",
    "dno": "D&O", "epl": "EPL", "auto": "Auto", "workers_comp": "Workers' Comp",
    "umbrella": "Umbrella", "any": "Policy",
}


def _money(v: float) -> str:
    return f"${v:,.0f}"


def _coverage(policy: Policy, line: str) -> Coverage | None:
    return next((c for c in policy.coverages if c.line == line), None)


def _cite(policy: Policy, cov: Coverage | None = None, field: str | None = None) -> str:
    parts = [f"Policy {policy.policy_number}"]
    if cov:
        parts.append(LINE_LABELS.get(cov.line, cov.line) + (f" ({cov.form})" if cov.form else ""))
    if field:
        parts.append(field)
    return " · ".join(parts)


def _check_rating(req: Requirement, policy: Policy) -> tuple[str, str, str | None]:
    from .carrier_rules import split_rating, size_meets
    cite = _cite(policy, field="carrier")
    minimum, min_size = req.value.get("min_rating"), req.value.get("min_size")
    if not minimum:
        return "needs_human", "Minimum rating could not be read from the contract.", cite
    actual, actual_size = split_rating(policy.carrier.am_best_rating)
    actual_size = policy.carrier.am_best_size or actual_size
    want = f"{minimum}{' ' + min_size if min_size else ''}"
    if not actual:
        return "not_met", f"Contract requires an A.M. Best rating of {want} or better; carrier {policy.carrier.name} is unrated.", cite
    try:
        ok = rating_meets(actual, minimum)
    except ValueError as e:
        return "needs_human", f"Could not compare ratings: {e}.", cite
    if not ok:
        return "not_met", f"Carrier rating {actual} is below the required {minimum}.", cite
    if not min_size:
        return "met", f"Carrier rating {actual} meets the required {minimum}.", cite
    if not actual_size:
        return "needs_human", (f"Rating {actual} meets {minimum}, but the contract also requires financial size class "
                               f"{min_size} and the policy data has no size class."), cite
    if size_meets(actual_size, min_size):
        return "met", f"Carrier rating {actual} {actual_size} meets the required {minimum} {min_size}.", cite
    return "not_met", f"Carrier size class {actual_size} is below the required {min_size} (rating {actual} is fine).", cite


def _check_admitted(req: Requirement, policy: Policy) -> tuple[str, str, str | None]:
    from .carrier_rules import is_rrg
    cite, c = _cite(policy, field="carrier"), policy.carrier
    if req.value.get("no_rrg"):
        if is_rrg(c):
            return "not_met", f"Contract does not accept risk retention groups; {c.name} is a risk retention group.", cite
        return "met", f"{c.name} is not a risk retention group.", cite
    if not c.admitted:
        return ("not_met", f"Contract requires an admitted carrier; {c.name} is not admitted "
                "(a risk retention group COI carries the guaranty-fund disclaimer).", cite)
    state = req.value.get("state")
    if not state:
        return "met", f"{c.name} is an admitted carrier.", cite
    if c.admitted_states is None:
        return "needs_human", f"Contract requires a carrier admitted in {state}; the policy data doesn't list the states {c.name} is admitted in.", cite
    if state in {s.upper() for s in c.admitted_states}:
        return "met", f"{c.name} is admitted in {state}.", cite
    return "not_met", f"Contract requires a carrier admitted in {state}; {c.name} is admitted in {', '.join(c.admitted_states)}.", cite


def rating_meets(actual: str, minimum: str) -> bool:
    a, m = actual.strip().upper(), minimum.strip().upper()
    if a not in AM_BEST_ORDER or m not in AM_BEST_ORDER:
        raise ValueError(f"unknown rating {a!r} / {m!r}")
    return AM_BEST_ORDER.index(a) <= AM_BEST_ORDER.index(m)


def is_statutory(req: Requirement) -> bool:
    return (req.kind == "other" and req.line == "workers_comp" and
            bool(re.search(r"statutory|required by (?:statute|law)", req.source_text, re.I)))


def _check_statutory(policy: Policy) -> tuple[str, str, str | None]:
    cov = _coverage(policy, "workers_comp")
    cite = _cite(policy, cov, "statutory coverage")
    if cov is None:
        return ("not_met", "Contract requires statutory workers' compensation; the policy has no Workers' Comp coverage.",
                _cite(policy))
    if cov.statutory is None:
        return "needs_human", "The policy data does not confirm statutory workers' compensation coverage.", cite
    if cov.statutory:
        return "met", "The policy confirms statutory workers' compensation coverage.", cite
    return "not_met", "The policy explicitly excludes statutory workers' compensation coverage.", cite


def check(req: Requirement, policy: PolicyInput) -> tuple[str, str, str | None]:
    if isinstance(policy, Policy):
        return _check(req, policy)
    all_policies = policies(policy)
    collective = req.line == "any" or req.kind in ("carrier_rating", "admitted_carrier", "notice_of_cancellation")
    if collective:
        # Every carrier and policy subject to a policy-wide term must satisfy it.
        results = [_check(req, p) for p in all_policies]
        rank = {"not_met": 0, "needs_human": 1, "met": 2}
        status = min((r[0] for r in results), key=rank.__getitem__)
        reasons = [f"{p.policy_number}: {r[1]}" for p, r in zip(all_policies, results)]
        cites = [r[2] for r in results if r[2]]
        return status, " ".join(reasons), " | ".join(cites) or None
    matches = [p for p in all_policies if _coverage(p, req.line)]
    if matches:
        # One policy must independently satisfy the line-specific requirement. Limits are not stacked.
        rank = {"met": 0, "needs_human": 1, "not_met": 2}
        return min((_check(req, p) for p in matches), key=lambda r: rank[r[0]])
    return _check(req, all_policies[0])


def _check(req: Requirement, policy: Policy) -> tuple[str, str, str | None]:
    if is_statutory(req):
        return _check_statutory(policy)
    label = LINE_LABELS.get(req.line, req.line)

    if req.kind == "coverage_limit":
        cov = _coverage(policy, req.line)
        if cov is None:
            return "not_met", f"Contract requires {label} coverage; the policy has no {label} coverage.", _cite(policy)
        basis = req.value.get("basis", "per_occurrence")
        if basis not in ("per_occurrence", "per_claim", "aggregate"):
            return "needs_human", f"Unknown limit basis {basis!r}.", _cite(policy, cov)
        if not isinstance(req.value.get("amount"), (int, float)):
            return "needs_human", "Limit amount could not be read from the contract.", _cite(policy, cov)
        required = float(req.value["amount"])
        if basis == "per_claim":
            actual = cov.per_claim if cov.per_claim is not None else cov.per_occurrence
        else:
            actual = getattr(cov, basis)
        nice = basis.replace("_", " ")
        if actual is None:
            return "needs_human", f"Policy has no {nice} limit recorded for {label}.", _cite(policy, cov)
        if actual >= required:
            return "met", f"{label} {nice} limit {_money(actual)} ≥ required {_money(required)}.", _cite(policy, cov, f"{nice} limit")
        return "not_met", f"{label} {nice} limit {_money(actual)} is below required {_money(required)}.", _cite(policy, cov, f"{nice} limit")

    if req.kind in ("additional_insured", "waiver_of_subrogation", "primary_noncontributory"):
        name = req.kind.replace("_", " ").replace("noncontributory", "non-contributory")
        if req.line == "any":                  # "Tenant's insurer shall waive ..." : every policy line
            missing = [LINE_LABELS.get(c.line, c.line) for c in policy.coverages if req.kind not in c.endorsements]
            if not missing:
                return "met", f"Every line on the policy carries the {name} endorsement.", _cite(policy, field="endorsements")
            return "not_met", f"Contract requires {name} on every policy; missing on {', '.join(missing)}.", \
                _cite(policy, field="endorsements")
        cov = _coverage(policy, req.line)
        if cov is None:
            return "not_met", f"Contract requires {name} on {label}; the policy has no {label} coverage.", _cite(policy)
        nice = {"additional_insured": "an additional insured", "waiver_of_subrogation": "a waiver of subrogation",
                "primary_noncontributory": "a primary and non-contributory"}[req.kind]
        if req.kind in cov.endorsements:
            return "met", f"{label} carries {nice} endorsement.", _cite(policy, cov, "endorsements")
        return "not_met", f"{label} has no {nice.split(' ', 1)[1]} endorsement.", _cite(policy, cov, "endorsements")

    if req.kind == "carrier_rating":
        return _check_rating(req, policy)
    if req.kind == "admitted_carrier":
        return _check_admitted(req, policy)
    if req.kind == "notice_of_cancellation":
        if not isinstance(req.value.get("days"), int):
            return "needs_human", "Notice period could not be read from the contract.", _cite(policy)
        need = int(req.value["days"])
        have = policy.notice_of_cancellation_days
        if have is None:
            return "needs_human", f"Contract requires {need} days' notice of cancellation; policy notice period not recorded.", _cite(policy)
        if have >= need:
            return "met", f"Policy gives {have} days' notice of cancellation (required {need}).", _cite(policy, field="cancellation")
        return "not_met", f"Policy gives {have} days' notice of cancellation; contract requires {need}.", _cite(policy, field="cancellation")

    return "needs_human", f"No rule for requirement kind {req.kind!r}.", None



def actual_label(req: Requirement, policy: PolicyInput, citation: str | None) -> str | None:
    """Display the actual field from the policies used by the deterministic check."""
    values = []
    cited = {part.split(" · ")[0] for part in citation.split(" | ")} if citation else set()
    for p in policies(policy):
        if cited and f"Policy {p.policy_number}" not in cited:
            continue
        cov = _coverage(p, req.line)
        value = None
        if req.kind == "coverage_limit" and cov:
            basis = req.value.get("basis", "per_occurrence")
            amount = getattr(cov, basis, None)
            if basis == "per_claim" and amount is None:
                amount = cov.per_occurrence
            value = _money(amount) if amount is not None else None
        elif req.kind == "carrier_rating":
            value = p.carrier.am_best_rating
            if value and p.carrier.am_best_size and p.carrier.am_best_size not in value.split():
                value += f" {p.carrier.am_best_size}"
        elif req.kind == "admitted_carrier":
            if req.value.get("no_rrg"):
                from .carrier_rules import is_rrg
                value = "Risk retention group" if is_rrg(p.carrier) else "Non-RRG carrier"
            elif p.carrier.admitted is not None:
                value = "Admitted" if p.carrier.admitted else "Non-admitted"
                if req.value.get("state") and p.carrier.admitted:
                    value = ", ".join(p.carrier.admitted_states or []) or "States unavailable"
        elif req.kind == "notice_of_cancellation" and p.notice_of_cancellation_days is not None:
            value = f"{p.notice_of_cancellation_days} days"
        elif is_statutory(req) and cov and cov.statutory is not None:
            value = "Statutory coverage" if cov.statutory else "Statutory coverage excluded"
        elif req.kind in ("additional_insured", "waiver_of_subrogation", "primary_noncontributory"):
            relevant = p.coverages if req.line == "any" else ([cov] if cov else [])
            if relevant:
                value = "Endorsement present" if all(req.kind in c.endorsements for c in relevant) else "Endorsement missing"
        if value is None and req.kind == "coverage_limit" and not cov:
            value = "Coverage missing"
        if value is not None:
            values.append(f"{p.policy_number}: {value}" if isinstance(policy, list) else value)
    return " | ".join(values) or None


def finding_payload(index: int, req: Requirement, finding: Finding | None = None) -> dict:
    return {"id": f"req-{index + 1}", "requirement_index": index, "line": req.line, "kind": req.kind,
            "required": req.value, "status": finding.status if finding else "pending",
            "actual_label": finding.actual_label if finding else None,
            "gap": finding.reason if finding and finding.status in ("not_met", "needs_human") else None,
            "reason": finding.reason if finding else None, "rule": finding.rule if finding else None,
            "contract_citation": {"anchor": req.source_anchor, "text": req.source_text},
            "policy_citation": finding.policy_citation if finding else None}


def compare(requirements: list[Requirement], policy: PolicyInput, flagged_anchors: set[str] | frozenset = frozenset(),
            human: dict[int, dict] | None = None, flags: list[dict] | None = None,
            shadow: dict[int, dict] | None = None) -> list[Finding]:
    """One finding per requirement; every verdict comes from decisions.decide_requirement.
    Pass `flags` (with optional requirement_ids) to scope flags to the requirements they name."""
    from .decisions import decide_requirement, flagged_indexes
    hit = flagged_indexes(requirements, flags) if flags is not None else None
    out = []
    for i, req in enumerate(requirements):
        d = decide_requirement(req, policy, flagged_anchors, (human or {}).get(i),
                               flagged=(i in hit) if hit is not None else None, shadow=(shadow or {}).get(i))
        out.append(Finding(requirement_index=i, status=d.status, reason=d.reason, rule=d.rule,
                           policy_citation=d.policy_citation, actual_label=actual_label(req, policy, d.policy_citation)))
    return out
