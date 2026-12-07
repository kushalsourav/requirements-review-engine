"""Deterministic comparison: plain code decides met / not_met / needs_human.

The LLM never makes the compliance call. It only reads the contract;
this module checks each extracted requirement against the policy.
"""
from __future__ import annotations

from .schemas import Coverage, Finding, Policy, Requirement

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


def check(req: Requirement, policy: Policy) -> tuple[str, str, str | None]:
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
    if req.kind == "__unused_rating":
        minimum = req.value.get("min_rating")
        if not minimum:
            return "needs_human", "Minimum rating could not be read from the contract.", _cite(policy, field="carrier")
        actual = policy.carrier.am_best_rating
        if not actual:
            return ("not_met",
                    f"Contract requires an A.M. Best rating of {minimum} or better; carrier {policy.carrier.name} is unrated.",
                    _cite(policy, field="carrier"))
        try:
            ok = rating_meets(actual, minimum)
        except ValueError as e:
            return "needs_human", f"Could not compare ratings: {e}.", _cite(policy, field="carrier")
        verdict = "meets" if ok else "is below"
        return ("met" if ok else "not_met",
                f"Carrier rating {actual} {verdict} the required {minimum}.", _cite(policy, field="carrier"))

    if req.kind == "admitted_carrier":
        if policy.carrier.admitted:
            return "met", f"{policy.carrier.name} is an admitted carrier.", _cite(policy, field="carrier")
        return ("not_met",
                f"Contract requires an admitted carrier; {policy.carrier.name} is not admitted "
                "(a risk retention group COI carries the guaranty-fund disclaimer).",
                _cite(policy, field="carrier"))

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


def compare(requirements: list[Requirement], policy: Policy, flagged_anchors: set[str] | frozenset = frozenset(),
            human: dict[int, dict] | None = None, flags: list[dict] | None = None) -> list[Finding]:
    """One finding per requirement; every verdict comes from decisions.decide_requirement.
    Pass `flags` (with optional requirement_ids) to scope flags to the requirements they name."""
    from .decisions import decide_requirement, flagged_indexes
    hit = flagged_indexes(requirements, flags) if flags is not None else None
    out = []
    for i, req in enumerate(requirements):
        d = decide_requirement(req, policy, flagged_anchors, (human or {}).get(i),
                               flagged=(i in hit) if hit is not None else None)
        out.append(Finding(requirement_index=i, status=d.status, reason=d.reason, rule=d.rule, policy_citation=d.policy_citation))
    return out
