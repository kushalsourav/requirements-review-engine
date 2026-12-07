"""Day-1 baseline extractor (no LLM).

It exists so the pipeline runs end to end without an API key, and it
becomes the baseline the Day-2 LLM extractor must beat in evals.
Confidence is lowered whenever the rule had to guess.
"""
from __future__ import annotations

import re

from .parse import split_sentences
from .schemas import Requirement, Section

LINE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("tech_eo", re.compile(r"technology errors|errors (?:and|&) omissions|tech(?:nology)? e&o|professional liability", re.I)),
    ("cyber", re.compile(r"cyber|network security|privacy liability", re.I)),
    ("dno", re.compile(r"directors (?:and|&) officers|\bd&o\b", re.I)),
    ("epl", re.compile(r"employment practices", re.I)),
    ("umbrella", re.compile(r"umbrella|excess liability", re.I)),
    ("auto", re.compile(r"automobile liability|auto liability|business auto", re.I)),
    ("workers_comp", re.compile(r"workers'? compensation", re.I)),
    ("general_liability", re.compile(r"general liability|\bcgl\b", re.I)),
]

_AMOUNT = re.compile(r"(?:\$|\bUSD\s?|\bUS\$\s?)\s?(\d[\d,]*(?:\.\d+)?)\s*(million|m\b)?", re.I)   # "$2,000,000", "USD 2M"
_FLOOR = re.compile(r"greater of|whichever is (?:greater|higher)", re.I)
_RATING = re.compile(r"A\.?\s?M\.?\s?Best[^.;]*?\b(A\+\+|A\+|A-|A|B\+\+|B\+|B-|B)(?=[\s,;.)]|$)", re.I)
_NOTICE = re.compile(r"(\d+)\s*(?:\(\d+\)\s*)?days'?\s*(?:prior\s+)?(?:written\s+)?notice[^.;]*cancel", re.I)
_NOTICE_ALT = re.compile(r"notice of cancellation[^.;]*?(\d+)\s*days", re.I)
_RATING_AFTER = re.compile(r"\b(?:rated|rating)\b[^.;]*?\b(A\+\+|A\+|A-|A|B\+\+|B\+|B-|B)(\s*/\s*[IVX]{1,4})?(?=[\s,;./)]|$)[^.;]*?A\.?\s?M\.?\s?Best", re.I)
_NOTICE_ANY = re.compile(r"(\d{1,3})\)?\s*(?:calendar\s+)?days", re.I)
_LABEL = {"workers_comp": "workers' compensation", "auto": "auto liability", "general_liability": "general liability"}
_STATUTORY = re.compile(r"(?:as )?required by (?:statute|law)|statutory", re.I)
_ADMITTED = re.compile(r"licensed (?:to do business )?in the state|licensed in\b|\badmitted\b|authorized to (?:do|transact) (?:insurance )?business|not a risk retention group|risk retention groups? (?:are|is|shall) not", re.I)


def _lines_in(sentence: str) -> list[str]:
    return [name for name, pat in LINE_PATTERNS if pat.search(sentence)]


def _amounts(sentence: str) -> list[tuple[float, int, int]]:
    out = []
    for m in _AMOUNT.finditer(sentence):
        value = float(m.group(1).replace(",", ""))
        if m.group(2):
            value *= 1_000_000
        out.append((value, m.start(), m.end()))
    return out


def _basis_for(sentence: str, end: int, next_start: int | None) -> tuple[str, bool]:
    """Look after the amount (up to the next amount) for 'per occurrence' / 'aggregate'.
    Returns (basis, was_explicit)."""
    stop = min(end + 40, next_start) if next_start is not None else end + 40
    window = sentence[end:stop].lower()
    if "aggregate" in window:
        return "aggregate", True
    if re.search(r"(?:per|each) claim", window):
        return "per_claim", True
    if re.search(r"(?:per|each) occurrence", window):
        return "per_occurrence", True
    return "per_occurrence", False


def extract_requirements(sections: list[Section]) -> list[Requirement]:
    reqs: list[Requirement] = []
    current_line: str | None = None  # carry the last coverage line mentioned, for short follow-up sentences

    for sec in sections:
        for sentence in split_sentences(sec.text):
            lines = _lines_in(sentence)
            if lines:
                current_line = lines[0]

            # Coverage limits
            amounts = _amounts(sentence)
            if amounts:
                line = lines[0] if lines else current_line
                if line:
                    for idx, (value, _start, end) in enumerate(amounts):
                        next_start = amounts[idx + 1][1] if idx + 1 < len(amounts) else None
                        basis, explicit = _basis_for(sentence, end, next_start)
                        conf = 0.9 if (lines and explicit) else 0.7 if lines else 0.55
                        if len(lines) > 1:
                            conf = min(conf, 0.6)  # several lines in one sentence: unsure which limit maps where
                        floor = bool(_FLOOR.search(sentence[max(0, _start - 40):_start]))
                        if floor and not explicit:
                            basis = "per_claim"
                        reqs.append(Requirement(
                            line=line, kind="coverage_limit",
                            value={"amount": value, "basis": basis, **({"floor": True} if floor else {})},
                            source_text=sentence, source_anchor=sec.anchor, confidence=conf,
                        ))

            low = sentence.lower()
            # Statutory cover with no amount ("workers' compensation as required by statute")
            if lines and not amounts and _STATUTORY.search(sentence):
                reqs.append(Requirement(line=lines[0], kind="other",
                                        value={"description": f"{_LABEL.get(lines[0], lines[0])} as required by statute"},
                                        source_text=sentence, source_anchor=sec.anchor, confidence=0.8))
            # Endorsements: the line named in the sentence; never the line carried over from an earlier
            # sentence (that labelled a lease's additional insured as Workers' Comp). Without a line:
            # additional insured -> general liability (where it almost always sits), waiver -> every policy.
            endorsement_line = lines[0] if lines else "general_liability"
            endorsement_conf = 0.85 if lines else 0.7
            if "additional insured" in low:
                reqs.append(Requirement(line=endorsement_line, kind="additional_insured",
                                        source_text=sentence, source_anchor=sec.anchor, confidence=endorsement_conf))
            if "waiver of subrogation" in low or ("waive" in low and "subrogation" in low):
                reqs.append(Requirement(line=lines[0] if lines else "any", kind="waiver_of_subrogation",
                                        source_text=sentence, source_anchor=sec.anchor, confidence=endorsement_conf))
            if "primary and non-contributory" in low or "primary and noncontributory" in low:
                reqs.append(Requirement(line=endorsement_line, kind="primary_noncontributory",
                                        source_text=sentence, source_anchor=sec.anchor, confidence=endorsement_conf))

            # Carrier-level requirements
            m = _RATING.search(sentence) or _RATING_AFTER.search(sentence)     # "A.M. Best A-" or "rated A-/VIII by A.M. Best"
            if m:
                from .carrier_rules import split_rating
                _, size = split_rating(sentence[m.start(1):m.start(1) + 12])
                reqs.append(Requirement(line="any", kind="carrier_rating",
                                        value={"min_rating": m.group(1).upper(), **({"min_size": size} if size else {})},
                                        source_text=sentence, source_anchor=sec.anchor, confidence=0.9))
            if _ADMITTED.search(sentence):
                from .carrier_rules import bans_rrg, state_in
                st = state_in(sentence)
                val = {"no_rrg": True} if bans_rrg(sentence) and not re.search(r"\badmitted\b", sentence, re.I) else (
                    {"state": st} if st else {})
                reqs.append(Requirement(line="any", kind="admitted_carrier", value=val,
                                        source_text=sentence, source_anchor=sec.anchor, confidence=0.8))
            n = _NOTICE.search(sentence) or _NOTICE_ALT.search(sentence)
            if not n and "cancel" in low and "notice" in low:          # "thirty (30) days' notice prior to any cancellation"
                n = _NOTICE_ANY.search(sentence)
            if n:
                reqs.append(Requirement(line="any", kind="notice_of_cancellation", value={"days": int(n.group(1))},
                                        source_text=sentence, source_anchor=sec.anchor, confidence=0.85))
    return dedupe(reqs)


def dedupe(reqs: list[Requirement]) -> list[Requirement]:
    """Same requirement stated twice (e.g. 'admitted insurers' + 'no risk retention groups'):
    keep one, preferring higher confidence, and join the evidence."""
    out: dict[tuple, Requirement] = {}
    for r in reqs:
        key = (r.line, r.kind, tuple(sorted(r.value.items())))
        if key not in out:
            out[key] = r
            continue
        kept = out[key]
        best = r if r.confidence > kept.confidence else kept
        merged_text = kept.source_text if r.source_text == kept.source_text else f"{kept.source_text} … {r.source_text}"
        out[key] = best.model_copy(update={"source_text": merged_text})
    return list(out.values())
