"""Deterministic matching and review routing across three contract readings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .basis import comparable_basis, quote_basis
from .carrier_rules import bans_rrg, normalize_carrier_requirement
from .decisions import decide_requirement
from .schemas import PolicyInput, Requirement

READERS = ("main", "evaluator", "rules")
STATES = {"AGREE": "agree", "POSSIBLE_MISS": "miss", "POSSIBLE_EXTRA": "extra", "CONFLICT": "conflict"}


def normalized(req: Requirement) -> Requirement:
    req = normalize_carrier_requirement(req)
    if req.kind == "other" and (bans_rrg(req.source_text) or bans_rrg(req.value.get("description"))):
        return req.model_copy(update={"line": "any", "kind": "admitted_carrier", "value": {"no_rrg": True}})
    if req.kind == "coverage_limit":
        basis = quote_basis(req.source_text, req.value.get("amount"))
        if basis and basis != req.value.get("basis"):
            return req.model_copy(update={"value": {**req.value, "basis": basis}})
    return req


def identity(req: Requirement):
    v = req.value
    if req.kind == "coverage_limit":
        key = (v.get("amount"), comparable_basis(v.get("basis")), bool(v.get("floor")), v.get("scope"))
    elif req.kind == "carrier_rating":
        key = (v.get("min_rating"), v.get("min_size"))
    elif req.kind == "admitted_carrier":
        key = (v.get("state"), bool(v.get("no_rrg")))
    elif req.kind == "notice_of_cancellation":
        key = (v.get("days"),)
    else:
        key = ()
    return req.kind, req.line, *key


def _words(text: str) -> list[str]:
    return re.findall(r"[\w$]+", text.casefold())


def _overlap(left: str, right: str) -> float:
    a, b = _words(left), _words(right)
    if a == b:
        return 1.0
    aa, bb = set(a), set(b)
    short = min(len(aa), len(bb))
    return len(aa & bb) / max(len(aa), len(bb)) if short >= 3 else 0.0


def _family(req: Requirement):
    if req.kind == "coverage_limit":
        return req.kind, req.line, comparable_basis(req.value.get("basis")), bool(req.value.get("floor")), req.value.get("scope")
    if req.kind == "admitted_carrier":
        return req.kind, req.line, bool(req.value.get("no_rrg"))
    return req.kind, req.line


def alignment(a: Requirement, b: Requirement) -> float:
    if a.kind != b.kind:
        return 0
    overlap = _overlap(a.source_text, b.source_text)
    same_anchor = a.source_anchor == b.source_anchor
    if a.kind == "other":
        return 5 + overlap if a.line == b.line and (overlap >= .37 if same_anchor else overlap >= .75) else 0
    if identity(a) == identity(b):
        return 10 + same_anchor
    if _family(a) == _family(b) and (same_anchor or overlap >= .65):
        return 2 + overlap
    # A line or basis read differently on precisely the same words is one disputed obligation.
    if same_anchor and overlap == 1 and a.kind in ("coverage_limit", "additional_insured",
                                                    "primary_noncontributory", "waiver_of_subrogation"):
        if a.kind != "coverage_limit" or (_family(a)[2:] == _family(b)[2:]):
            return 4
    return 0


@dataclass
class Group:
    readings: dict[str, Requirement]
    main_indexes: list[int] = field(default_factory=list)


def groups(main: list[Requirement], evaluator: list[Requirement], rules: list[Requirement]) -> list[Group]:
    out: list[Group] = []
    for source, reqs in zip(READERS, (main, evaluator, rules)):
        additions = [(i, normalized(r)) for i, r in enumerate(reqs)]
        # One-to-one alignment. Do exact matches first so a conflicting reading cannot
        # steal a group that another obligation in the same source matches exactly.
        links = sorted(((max(alignment(prev, r) for prev in g.readings.values()), i, j)
                        for i, r in additions for j, g in enumerate(out)), reverse=True)
        used = set()
        for strength, i, j in links:
            if not strength or i in used or source in out[j].readings:
                continue
            out[j].readings[source] = additions[i][1]
            used.add(i)
        for i, r in additions:
            if i in used:
                continue
            duplicate = next((g for g in out if source in g.readings
                              and alignment(g.readings[source], r) >= (5 if r.kind == "other" else 10)), None)
            if duplicate:
                if source == "main":
                    duplicate.main_indexes.append(i)
                if r.confidence > duplicate.readings[source].confidence:
                    duplicate.readings[source] = r
                continue
            out.append(Group({source: r}, [i] if source == "main" else []))
    return out


def _reading(r: Requirement, policy: PolicyInput) -> dict:
    decision = decide_requirement(r.model_copy(update={"confidence": 1.0}), policy)
    return {"line": r.line, "kind": r.kind, "value": r.value, "anchor": r.source_anchor,
            "quote": r.source_text, "status": decision.status, "rule": decision.rule, "reason": decision.reason}


def _majority(rd, readings, comparing):
    """The (fields, outcome) reading most readers give, the readers giving it, and its size.
    Ties go to the reading that includes main."""
    keys = {s: (identity(rd[s]), readings[s]["status"]) for s in comparing}
    best = max(keys.values(), key=lambda k: (sum(v == k for v in keys.values()), k == keys.get("main")))
    backers = [s for s in comparing if keys[s] == best]
    return best, backers


def _same_but_line(rd, readings, comparing) -> bool:
    """Every reader has the same outcome and the same fields apart from the line: one reader tied the
    obligation to a line ("General Liability"), another left it general. Not worth a person's time."""
    if len({readings[s]["status"] for s in comparing}) != 1:
        return False
    return len({(k[0], *k[2:]) for k in (identity(rd[s]) for s in comparing)}) == 1


def reconcile(main, evaluator, rules, policy: PolicyInput, *, primary_rules: bool = False):
    ready = evaluator["status"] == "available"
    reads = evaluator["requirements"] if ready else []
    requirements, items, index_map = [], [], {}
    counts = dict.fromkeys(STATES.values(), 0)
    for group in groups(main, reads, rules):
        rd = group.readings
        winner = next(rd[s] for s in READERS if s in rd)
        readings = {s: _reading(rd[s], policy) if s in rd else None for s in READERS}
        comparing = [s for s in rd if not (primary_rules and s == "rules")]
        variants = {(identity(rd[s]), readings[s]["status"]) for s in comparing}
        if "main" not in rd:
            state = "POSSIBLE_MISS"
            providers = "evaluator and rules" if len(rd) == 2 else "evaluator only" if "evaluator" in rd else "rules only"
            reason = f"The main reader missed this obligation. Found by {providers}."
        elif len(variants) > 1 and _same_but_line(rd, readings, comparing):
            state, reason = "AGREE", "All readers reach the same outcome; they differ only on which coverage line it sits under."
        elif len(variants) > 1 and "main" in _majority(rd, readings, comparing)[1] \
                and len(_majority(rd, readings, comparing)[1]) >= 2:
            # The main reading has a second reader behind it (same fields, same outcome): the odd one out
            # is noted, not sent to a person. A main reading nobody backs still goes to a person.
            _, backers = _majority(rd, readings, comparing)
            odd = [s for s in comparing if s not in backers]
            state, reason = "AGREE", f"Two readers agree; the {' and '.join(odd)} read it differently."
        elif len(variants) > 1:
            state, reason = "CONFLICT", "The readers found different fields or policy outcomes for this obligation."
        elif ready and not primary_rules and rd.keys() == {"main"}:
            state, reason = "POSSIBLE_EXTRA", "Only the main reader recorded this obligation. Confirm its scope and wording."
        else:
            state, reason = "AGREE", "The available readings of this obligation agree."
        counts[STATES[state]] += 1
        index = len(requirements)
        requirements.append(winner)
        index_map.update({i: index for i in group.main_indexes})
        items.append({"requirement_index": index, "state": state, "reason": reason, **readings,
                      "quotes": {name: value["quote"] for name, value in readings.items() if value}})
    info = {"status": evaluator["status"], "evaluator_model": evaluator.get("model"), "reason": evaluator.get("reason"),
            "fallback_errors": evaluator.get("fallback_errors", []),
            "counts": counts, "agreement_rate": counts["agree"] / len(items) if ready and items else None, "items": items}
    return requirements, info, index_map


def remap_flags(flags: list[dict], indexes: dict[int, int]) -> list[dict]:
    return [{**f, "requirement_ids": sorted({indexes[i] for i in f["requirement_ids"] if i in indexes})}
            if f.get("requirement_ids") else f for f in flags]


def shadow_index(live_eval: dict | None) -> dict[int, dict]:
    return {item["requirement_index"]: item for item in (live_eval or {}).get("items", [])}


def new_audit_items(existing, offered):
    seen = [normalized(r) for r in existing]
    unique = []
    for r in map(normalized, offered):
        if not any(alignment(x, r) for x in seen):
            seen.append(r)
            unique.append(r)
    return unique
