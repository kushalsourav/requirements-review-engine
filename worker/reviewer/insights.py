"""Insight cards: the review's outcome as a small set of typed cards (generative UI over AG-UI).

The pipeline sends them as a CUSTOM "insights" event after the cross-check (draft) and again after the
report (final). Every number on a card is computed here from the findings and the policy; the only
model-written text is the report summary, which the judge has already fact-checked. The browser
renders each card by its "type"; unknown types are skipped, so new cards can be added without
breaking older pages.
"""
from __future__ import annotations

from .schemas import Finding, PolicyInput, Requirement, policies

LINES = {"general_liability": "General Liability", "tech_eo": "Tech E&O", "cyber": "Cyber", "dno": "D&O",
         "epl": "EPL", "auto": "Auto", "workers_comp": "Workers' Comp", "umbrella": "Umbrella", "any": "All policies"}
BASIS = {"per_occurrence": "per occurrence", "per_claim": "per claim", "aggregate": "aggregate"}
ENDORSEMENTS = {"additional_insured": "Additional insured", "waiver_of_subrogation": "Waiver of subrogation",
                "primary_noncontributory": "Primary and non-contributory"}
CARRIER = {"carrier_rating", "admitted_carrier", "notice_of_cancellation"}


def _actual(req: Requirement, policy: PolicyInput) -> float | None:
    """The best limit any one policy carries for this line and basis (None: no such coverage)."""
    basis, best = (req.value or {}).get("basis", "per_occurrence"), None
    for p in policies(policy):
        for c in p.coverages:
            if c.line != req.line:
                continue
            amount = (c.per_claim if c.per_claim is not None else c.per_occurrence) if basis == "per_claim" \
                else getattr(c, basis, None)
            if amount is not None:
                best = amount if best is None else max(best, amount)
            elif best is None:
                best = 0.0                      # the line exists but carries no limit for this basis
    return best


def _src(req: Requirement) -> dict:
    return {"anchor": req.source_anchor, "quote": req.source_text}


def build(requirements: list[Requirement], findings: list[Finding], policy: PolicyInput,
          live: dict | None = None, report: dict | None = None, phase: str = "draft") -> dict:
    cards: list[dict] = []
    counts = {"met": 0, "not_met": 0, "needs_human": 0, "dismissed": 0}
    for f in findings:
        counts[f.status] = counts.get(f.status, 0) + 1
    total = len(findings) - counts["dismissed"]

    verdict = ("not_compliant" if counts["not_met"] else "needs_review" if counts["needs_human"]
               else "compliant" if total else "empty")
    summary = (report or {}).get("summary") or None
    cards.append({"type": "verdict", "id": "verdict", "verdict": verdict, "counts": {**counts, "total": total},
                  "summary": summary, "summary_source": (report or {}).get("source")})

    gaps, uncovered, endorsements, carrier, other = [], [], [], [], []
    for f in findings:
        if f.status != "not_met":
            continue
        r = requirements[f.requirement_index]
        line = LINES.get(r.line, r.line)
        if r.kind == "coverage_limit":
            required = float((r.value or {}).get("amount") or 0)
            actual = _actual(r, policy)
            if actual is None:
                uncovered.append({"line": line, "required": required, "basis": BASIS.get(r.value.get("basis"), ""),
                                  **_src(r), "rule": f.rule})
            else:
                gaps.append({"line": line, "basis": BASIS.get(r.value.get("basis"), ""), "required": required,
                             "actual": actual, "shortfall": max(required - actual, 0.0),
                             "pct": round(100 * actual / required) if required else None,
                             "floor": bool(r.value.get("floor")), **_src(r), "rule": f.rule})
        elif r.kind in ENDORSEMENTS:
            endorsements.append({"name": ENDORSEMENTS[r.kind], "line": line, **_src(r), "rule": f.rule})
        elif r.kind in CARRIER:
            carrier.append({"what": r.kind.replace("_", " "), "reason": f.reason, **_src(r), "rule": f.rule})
        else:
            other.append({"what": (r.value or {}).get("description") or r.source_text, "line": line,
                          "reason": f.reason, **_src(r), "rule": f.rule})

    if gaps or uncovered:
        shortfall = sum(g["shortfall"] for g in gaps) + sum(u["required"] for u in uncovered)
        cards.append({"type": "exposure", "id": "exposure", "lines": len({g["line"] for g in gaps} | {u["line"] for u in uncovered}),
                      "limits_short": len(gaps) + len(uncovered), "shortfall_total": shortfall,
                      "largest": max([*gaps, *({**u, "shortfall": u["required"]} for u in uncovered)],
                                     key=lambda g: g["shortfall"])})
    for i, g in enumerate(sorted(gaps, key=lambda g: -g["shortfall"])):
        cards.append({"type": "limit_gap", "id": f"gap-{i}", **g})
    for i, u in enumerate(uncovered):
        cards.append({"type": "missing_coverage", "id": f"missing-{i}", **u})
    if endorsements:
        cards.append({"type": "endorsements", "id": "endorsements", "items": endorsements})
    if carrier:
        cards.append({"type": "carrier", "id": "carrier", "items": carrier})
    for i, o in enumerate(other):
        cards.append({"type": "other_gap", "id": f"other-{i}", **o})

    open_items = []
    for f in findings:
        if f.status == "needs_human":
            r = requirements[f.requirement_index]
            open_items.append({"what": (r.value or {}).get("description") or r.source_text, "reason": f.reason,
                               "rule": f.rule, **_src(r)})
    if open_items:
        cards.append({"type": "needs_review", "id": "needs-review", "items": open_items})

    if live:
        items = live.get("items") or []
        if live.get("status") == "available":
            readers = {3: 0, 2: 0, 1: 0}
            for it in items:
                n = sum(1 for s in ("main", "evaluator", "rules") if it.get(s))
                readers[min(max(n, 1), 3)] += 1
            cards.append({"type": "confidence", "id": "confidence", "model": live.get("evaluator_model"),
                          "agreement": live.get("agreement_rate"), "counts": live.get("counts") or {},
                          "readers": readers, "total": len(items),
                          "fallbacks": live.get("fallback_errors") or [],
                          "health": (live.get("run_health") or {}).get("score"),
                          "report_check": live.get("report_faithfulness"), "usage": live.get("usage")})
            # a reviewer's answer settles a disagreement: the final cards drop the ones a person decided
            decided = {f.requirement_index for f in findings if f.rule == "R0.human"}
            open_dis = [it for it in items if it.get("state") in ("CONFLICT", "POSSIBLE_MISS", "POSSIBLE_EXTRA")
                        and it.get("requirement_index") not in decided]
            for i, it in enumerate(open_dis):
                ref = it.get("main") or it.get("evaluator") or it.get("rules") or {}
                cards.append({"type": "disagreement", "id": f"dis-{i}", "state": it["state"], "reason": it.get("reason"),
                              "anchor": ref.get("anchor"), "quote": ref.get("quote"),
                              "readings": {s: ({"status": it[s]["status"], "rule": it[s]["rule"],
                                                "line": LINES.get(it[s]["line"], it[s]["line"]), "kind": it[s]["kind"]}
                                               if it.get(s) else None) for s in ("main", "evaluator", "rules")}})
        else:
            cards.append({"type": "confidence", "id": "confidence", "unavailable": True, "model": live.get("evaluator_model"),
                          "reason": live.get("reason"), "fallbacks": live.get("fallback_errors") or []})

    if report and (report.get("gaps") or report.get("email")):
        cards.append({"type": "ask_client", "id": "ask-client", "asks": report.get("gaps") or [],
                      "email": report.get("email"), "source": report.get("source")})
    return {"phase": phase, "cards": cards}
