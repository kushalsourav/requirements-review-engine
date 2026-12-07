"""One-to-one evaluation of requirements and their decisions."""
from __future__ import annotations

from collections import Counter, defaultdict

from .basis import comparable_basis

VERDICTS = ("met", "not_met", "needs_human", "missing")
STATUS = VERDICTS[:-1]
FIELDS = ("amount", "basis", "line")
IDENTITY_FIELDS = {
    "coverage_limit": ("amount", "basis", "floor", "scope"),
    "carrier_rating": ("min_rating", "min_size"),
    "admitted_carrier": ("state", "no_rrg"),
    "notice_of_cancellation": ("days",),
}
OPS = ("calls", "tokens", "seconds", "cost_usd", "fallbacks", "repetition_stops",
       "rejections", "audit_additions", "verify_concerns")


def ratio(n, d):
    return n / d if d else None


def identity(item: dict) -> tuple:
    kind, values = item["kind"], item.get("value") or {}
    return (kind, item["line"], *(comparable_basis(values.get(field)) if field == "basis" else values.get(field)
                                 for field in IDENTITY_FIELDS.get(kind, ())))


def match(gold: list[dict], predicted: list[dict]) -> dict[int, int]:
    """Return gold index → prediction index. Prefer the same anchor within each identity group."""
    candidates = defaultdict(list)
    for pi, pred in enumerate(predicted):
        candidates[identity(pred)].append(pi)
    matches, used = {}, set()
    for prefer_anchor in (True, False):
        for gi, item in enumerate(gold):
            if gi in matches:
                continue
            for pi in candidates[identity(item)]:
                if pi in used or (prefer_anchor and item.get("anchor") != predicted[pi].get("anchor")):
                    continue
                matches[gi] = pi
                used.add(pi)
                break
    return matches


def _evidence(first, second):
    first, second = (" ".join(item.get("quote", "").casefold().split()) for item in (first, second))
    return bool(first and second and (first in second or second in first))


def field_pairs(gold, predicted, matches):
    """Use exact matches first, then diagnose field errors on identifiable unmatched obligations."""
    pairs = dict(matches)
    leftover = set(range(len(predicted))) - set(matches.values())
    for gi, item in enumerate(gold):
        if gi in pairs:
            continue
        scored = []
        for pi in sorted(leftover):
            p = predicted[pi]
            if p["kind"] != item["kind"]:
                continue
            value = item.get("value") or {}
            actual = p.get("value") or {}
            evidence = _evidence(item, p)
            anchored = item.get("anchor") == p.get("anchor")
            agreements = sum(actual.get(k) == v for k, v in value.items())
            if evidence or (anchored and (p["line"] == item["line"] or agreements)):
                scored.append(((evidence, anchored, agreements, p["line"] == item["line"]), pi))
        scored.sort(reverse=True)
        if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            _, pi = scored[0]
            pairs[gi] = pi
            leftover.remove(pi)
    return pairs


def _status(pred):
    status = pred.get("status") if pred else None
    return status if status in STATUS else "missing"


def _summarize(counts, matrix):
    tp, extracted, gold = (counts.get(k, 0) for k in ("matched", "extracted", "gold"))
    dangerous = matrix["not_met"]["met"]
    false_failure = matrix["met"]["not_met"]
    routed = counts.get("routed", 0)
    return {
        "recall": ratio(tp, gold), "precision": ratio(tp, extracted), "f1": ratio(2 * tp, gold + extracted),
        "verdict_accuracy": ratio(counts.get("correct", 0), tp),
        "field_accuracy": {k: ratio(counts.get(k + "_correct", 0), counts.get(k + "_total", 0)) for k in FIELDS},
        "confusion": matrix, "critical_errors": dangerous + false_failure, "dangerous_passes": dangerous,
        "false_failures": false_failure, "routing_rate": ratio(routed, extracted),
        "unnecessary_escalations": counts.get("unnecessary", 0), "unnecessary_rate": ratio(counts.get("unnecessary", 0), routed),
        "missed_escalations": counts.get("missed_escalation", 0), "counts": dict(counts),
    }


def _matrix():
    return {g: dict.fromkeys(VERDICTS, 0) for g in VERDICTS}


def score(gold: list[dict], predicted: list[dict], ops: dict | None = None) -> tuple[dict, dict]:
    matches = match(gold, predicted)
    counts = Counter(gold=len(gold), extracted=len(predicted), matched=len(matches))
    confusion = _matrix()
    rows = []
    for gi, item in enumerate(gold):
        pi = matches.get(gi)
        p = predicted[pi] if pi is not None else None
        actual, want = _status(p), item["status"]
        confusion[want][actual] += 1
        counts["correct"] += actual == want
        routed = p and p.get("automated_status", actual) == "needs_human"
        counts["unnecessary"] += bool(routed and want != "needs_human")
        counts["missed_escalation"] += bool(p and want == "needs_human"
                                           and p.get("automated_status", actual) in ("met", "not_met"))
        rows.append({"gold": item, "predicted": p})
    extra = [p for i, p in enumerate(predicted) if i not in matches.values()]
    for p in extra:
        confusion["missing"][_status(p)] += 1
    counts["routed"] = sum(p.get("automated_status", _status(p)) == "needs_human" for p in predicted)
    for gi, pi in field_pairs(gold, predicted, matches).items():
        want, got = gold[gi], predicted[pi]
        for field in FIELDS:
            spec = want["value"]
            if field == "line" or field in spec:
                counts[field + "_total"] += 1
                counts[field + "_correct"] += want["line"] == got["line"] if field == "line" else spec[field] == got["value"].get(field)
    metrics = _summarize(counts, confusion)
    metrics.update(ops or {})
    for state in STATUS:
        metrics[state] = sum(_status(p) == state for p in predicted)
    return metrics, {"items": rows, "extra": extra}


def aggregate(trials: list[dict], repeats: int) -> dict:
    """Build the run score and case summaries from persisted trial data."""
    valid = [t for t in trials if t["metrics"] is not None]
    grouped = defaultdict(list)
    for t in trials:
        grouped[t["case_id"]].append(t)
    cases, consistent, comparable = [], 0, 0
    for case_id, rows in sorted(grouped.items()):
        completed = [t for t in rows if t["metrics"] is not None]
        gold = rows[0]["gold"]
        repeat_statuses = defaultdict(list)
        for t in completed:
            for item in t["diff"]["items"]:
                repeat_statuses[item["gold"]["id"]].append(_status(item["predicted"]))
        flaky = sorted(key for key, statuses in repeat_statuses.items() if len(set(statuses)) > 1)
        comparable_count = sum(len(statuses) > 1 for statuses in repeat_statuses.values())
        stable = comparable_count - len(flaky)
        comparable += comparable_count
        consistent += stable
        sub = combine(completed)
        ranges = {}
        for status in STATUS:
            values = [t["metrics"][status] for t in completed]
            ranges[status] = {"mean": ratio(sum(values), len(values)), "min": min(values, default=None),
                              "max": max(values, default=None)}
        finished = len(completed) + sum(bool(t["error"]) for t in rows)
        passing = len(completed) == repeats and all(
            t["metrics"]["counts"]["correct"] == t["metrics"]["counts"]["gold"]
            and t["metrics"]["counts"]["extracted"] == t["metrics"]["counts"]["matched"] for t in completed)
        cases.append({"id": case_id, "tags": gold["tags"], "expected_counts": gold["expected_counts"],
                      "got": ranges, "done": finished, "consistency": ratio(stable, comparable_count), "flaky": flaky,
                      "verdicts": {k: sorted(set(v)) for k, v in repeat_statuses.items()},
                      "status": "running" if finished < repeats else "pass" if passing else "flaky" if flaky else "fail",
                      **sub})
    return {"completed": len(valid) + sum(bool(t["error"]) for t in trials),
            "failed": sum(bool(t["error"]) for t in trials), "trial_count": len(trials),
            "consistency": ratio(consistent, comparable), "cases": cases, **combine(valid)}


def combine(valid: list[dict]) -> dict:
    matrix, counts = _matrix(), Counter()
    for t in valid:
        m = t["metrics"]
        counts.update(m["counts"])
        for g in VERDICTS:
            for p in VERDICTS:
                matrix[g][p] += m["confusion"][g][p]
    metrics = _summarize(counts, matrix)
    for key in OPS:
        values = [t["metrics"].get(key) for t in valid]
        metrics[key] = sum(values) if values and all(v is not None for v in values) else None
    metrics["avg_cost_usd"] = ratio(metrics["cost_usd"], len(valid)) if metrics["cost_usd"] is not None else None
    metrics["avg_seconds"] = ratio(metrics["seconds"], len(valid)) if metrics["seconds"] is not None else None
    evaluator = [t["metrics"]["evaluator"] for t in valid if t["metrics"].get("evaluator")]
    shadow = {key: sum(row[key] for row in evaluator) for key in
              ("gold", "extracted", "matched", "conflicts", "confirmed_conflicts")}
    metrics["evaluator"] = {
        **shadow,
        "trials": len(evaluator),
        "recall": ratio(shadow["matched"], shadow["gold"]),
        "precision": ratio(shadow["matched"], shadow["extracted"]),
        "conflict_precision": ratio(shadow["confirmed_conflicts"], shadow["conflicts"]),
    } if evaluator else None
    metrics["fallback_rate"] = ratio(metrics["fallbacks"], len(valid)) if metrics["fallbacks"] is not None else None
    return metrics



def score_evaluator(gold: list[dict], live: dict) -> dict | None:
    """Score the independent reading, and check flagged conflicts against full gold cases."""
    if live.get("status") != "available":
        return None
    items = live["items"]
    predicted = [i["evaluator"] for i in items if i.get("evaluator")]
    result = {"gold": len(gold), "extracted": len(predicted), "matched": len(match(gold, predicted)),
              "conflicts": 0, "confirmed_conflicts": 0}
    for item in items:
        main, independent = item.get("main"), item.get("evaluator")
        if item["state"] != "CONFLICT" or not main or not independent:
            continue
        if identity(main) == identity(independent) and main["status"] == independent["status"]:
            continue
        result["conflicts"] += 1
        correct = any(identity(g) == identity(main) and g["status"] == main["status"] for g in gold) if main else False
        result["confirmed_conflicts"] += int(not correct)
    return result
