"""Deterministic report faithfulness and run health, plus one clarity judgment."""
from __future__ import annotations

import json
import re
from decimal import Decimal

from langchain_core.messages import HumanMessage, SystemMessage

from .checks import _json, _model, invoke_check
from .report import template
from .schemas import PolicyInput, policies

_MONEY = re.compile(r"(?:\$\s*|\bUSD\s*)([\d,]+(?:\.\d+)?)\s*(million\b|billion\b|thousand\b|[mkb]\b)?|"
                    r"\b([\d,]+(?:\.\d+)?)\s*(million\b|billion\b|thousand\b)?\s+(?:US\s+)?dollars?\b", re.I)
_MULTIPLIER = {"": 1, "m": 10**6, "million": 10**6, "b": 10**9, "billion": 10**9, "k": 10**3, "thousand": 10**3}
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_DAY_WORD = rf"(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_ONES[1:10])}))?|(?:{'|'.join(_ONES)})"
_DAY = re.compile(rf"\b(\d[\d,]*|{_DAY_WORD})(?:\s*\(\s*(\d[\d,]*)\s*\))?\s*(?:-\s*)?(?:business\s+|calendar\s+)?days?\b", re.I)
_LETTER = r"(?:A\+\+|A\+|A-|A|B\+\+|B\+|B-|B|C\+\+|C\+|C-|C|D)"
_SIZE = r"(?:XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)"
_RATING = re.compile(rf"(?:(?i:(?:A\.?\s*M\.?\s*Best|ratings?|rated)\s*(?:financial strength\s*)?"
                     rf"(?:ratings?\s*)?(?:(?:of|is|at least|or better|at|below|above|not lower than|meets|required)\s+)*)"
                     rf"\(?({_LETTER})(?![A-Za-z0-9+-])(?:\s*[/,-]?\s*({_SIZE})\b)?|\b([ABC][+-]{{1,2}})(?![A-Za-z0-9+-])"
                     rf"(?:\s*[/,-]?\s*({_SIZE})\b)?)")
_SIZE_CLASS = re.compile(rf"(?i:\bsize class\s+)(?:\(?({_SIZE})\b)")


def _day(value: str) -> int:
    if value[0].isdigit():
        return int(value.replace(",", ""))
    pieces = value.lower().replace("-", " ").split()
    if pieces[0] in _ONES:
        return _ONES.index(pieces[0])
    return (2 + _TENS.index(pieces[0])) * 10 + (_ONES.index(pieces[1]) if len(pieces) > 1 else 0)


def facts(text: str) -> set[tuple[str, object]]:
    out = set()
    for m in _MONEY.finditer(text):
        number, unit = (m[1], m[2]) if m[1] else (m[3], m[4])
        out.add(("amount", Decimal(number.replace(",", "")) * _MULTIPLIER[(unit or "").lower()]))
    out.update(("days", _day(m[1])) for m in _DAY.finditer(text))
    out.update(("days", _day(m[2])) for m in _DAY.finditer(text) if m[2])
    for m in _RATING.finditer(text):
        rating, size = (m[1], m[2]) if m[1] else (m[3], m[4])
        out.add(("rating", rating))
        if size:
            out.update({("size", size), ("rating_size", (rating, size))})
    out.update(("size", m[1]) for m in _SIZE_CLASS.finditer(text))
    return out


def evidence(state: dict) -> set[tuple[str, object]]:
    allowed = set()
    from .carrier_rules import split_rating

    def rating(letter, size):
        if letter:
            allowed.add(("rating", letter))
        if size:
            allowed.add(("size", size))
        if letter and size:
            allowed.add(("rating_size", (letter, size)))

    for p in policies(state["policy"]):
        letter, size = split_rating(p.carrier.am_best_rating)
        rating(letter, p.carrier.am_best_size or size)
        if p.notice_of_cancellation_days is not None:
            allowed.add(("days", p.notice_of_cancellation_days))
        for c in p.coverages:
            for value in (c.per_claim, c.per_occurrence, c.aggregate):
                if value is not None:
                    allowed.add(("amount", Decimal(str(value))))
    for f in state["findings"]:
        if f.status == "dismissed":
            continue
        r = state["requirements"][f.requirement_index]
        v = r.value
        if v.get("amount") is not None:
            allowed.add(("amount", Decimal(str(v["amount"]))))
        if v.get("days") is not None:
            allowed.add(("days", v["days"]))
        rating(v.get("min_rating"), v.get("min_size"))
        allowed.update(facts(r.source_text))
        allowed.update(facts(f.reason))
    return allowed


_POLICY_ASSERTION = re.compile(
    r"\b(?:policy|certificate|insurer|carrier|insurance)\b\s*(?:currently\s+)?"
    r"(?:has|lists?|shows?|carries|provides|offers|includes|gives|is rated|is limited to)\b", re.I)
_REQUIREMENT_CLAUSE = re.compile(r";|\.(?!\d)|\b(?:but|whereas|while)\b|\b(?:contract|requirement)\b", re.I)
_COVERAGE_NAMES = {
    "cyber": r"\bcyber\b", "tech_eo": r"\be&o\b|errors and omissions|professional liability",
    "general_liability": r"\b(?:cgl|general liability)\b", "workers_comp": r"workers[’']? comp",
    "umbrella": r"\b(?:umbrella|excess liability)\b", "auto": r"\b(?:auto|automobile)\b",
}


def _policy_amounts(policy: PolicyInput, claim: str) -> set:
    lines = {name for name, pattern in _COVERAGE_NAMES.items() if re.search(pattern, claim, re.I)}
    return {Decimal(str(v)) for p in policies(policy) for c in p.coverages if not lines or c.line in lines
            for v in (c.per_claim, c.per_occurrence, c.aggregate) if v is not None}


def _unsupported(line: str, allowed: set, policy: PolicyInput | None) -> set:
    unsupported = facts(line) - allowed
    if policy is not None:
        for assertion in _POLICY_ASSERTION.finditer(line):
            claim = _REQUIREMENT_CLAUSE.split(line[assertion.end():], maxsplit=1)[0]
            actual = _policy_amounts(policy, claim)
            for kind, value in facts(claim):
                if kind == "amount" and value not in actual:
                    unsupported.add(("policy amount", value))
    return unsupported


def sanitize(report: dict, fallback: dict, allowed: set, policy: PolicyInput | None = None) -> tuple[dict, list[dict]]:
    repaired = dict(report)
    invalid = []
    for key in ("summary", "gaps", "open", "email"):
        field = report.get(key)
        entries = field if isinstance(field, list) else str(field or "").splitlines()
        bad = {}
        for i, line in enumerate(entries):
            unsupported = _unsupported(line, allowed, policy)
            if unsupported:
                bad[i] = {f"{kind}: {value}" for kind, value in unsupported}
                invalid.append({"part": key, "line": i + 1, "unsupported": sorted(bad[i])})
        if bad and isinstance(field, list) and len(entries) == len(fallback[key]):
            repaired[key] = [fallback[key][i] if i in bad else entry for i, entry in enumerate(entries)]
        elif bad or key == "email" and not field:
            repaired[key] = fallback[key]
    return repaired, invalid


def health(state: dict) -> dict:
    readers = [state.get("extract_stats") or {}, (state.get("evaluator") or {}).get("stats") or {}]
    calls = sum(row.get("model_calls", row.get("steps", 0)) or 0 for row in readers)
    rejections = sum(row.get("rejected") or 0 for row in readers)
    repetition = sum(row.get("repetition_stops") or 0 for row in readers)
    fallback = sum(row.get("fallbacks") or 0 for row in readers) + int("LLM fallback" in state.get("extractor", ""))
    unfixed = sum(row.get("unfixed_rejections") or 0 for row in readers)
    seconds = max(row.get("seconds") or 0 for row in readers)
    values = {"calls": calls, "rejections": rejections, "repetition_stops": repetition,
              "fallbacks": fallback, "unfixed_rejections": unfixed, "seconds": seconds}
    penalties = {"calls": min(15, max(0, calls - 6)), "rejections": min(20, rejections * 2),
                 "repetition_stops": min(24, repetition * 8), "fallbacks": min(24, fallback * 8),
                 "unfixed_rejections": min(25, unfixed * 5), "seconds": min(15, int(max(0, seconds - 45) / 10))}
    return {"score": max(0, 100 - sum(penalties.values())), "measurements": values, "penalties": penalties}


def judge(state: dict, cfg: dict, session: str | None):
    fallback = template(state["report_rows"], state["summary"])
    report, invalid = sanitize(state["report"], fallback, evidence(state), state["policy"])
    clarity = None
    reason = None
    if report.get("source") != "off":
        try:
            found = _model(cfg, "judge_model_factory", session)
            if found:
                model, name = found
                reply = invoke_check(model, name, "judge", cfg, [
                    SystemMessage('Rate the report’s clarity for an insurance reviewer from 1 to 5. '
                                  'Assess wording and organization only. Respond in JSON with integer "score" '
                                  'and a one-sentence "reason".'),
                    HumanMessage(json.dumps({k: report[k] for k in ("summary", "gaps", "open", "email")})),
                ])
                data = _json(reply.text) or {}
                if type(data.get("score")) is int and 1 <= data["score"] <= 5 and isinstance(data.get("reason"), str):
                    clarity, reason = data["score"], data["reason"].strip()[:350]
                else:
                    reason = "Judge returned no usable clarity score"
            else:
                reason = "No clarity judge model is configured"
        except Exception as exc:
            reason = f"Clarity judge unavailable ({type(exc).__name__})"
    return report, {"replaced": len(invalid), "lines": invalid, "clarity": clarity, "clarity_reason": reason}, health(state)
