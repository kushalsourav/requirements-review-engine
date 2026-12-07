"""LLM extractor: same output schema as the rules extractor.

The model only extracts. It must quote the contract word for word;
`ground()` then checks every quote really appears in the cited section.
A quote that can't be found is treated as a possible hallucination and
forced to low confidence, so the confidence gate sends it to a human.
"""
from __future__ import annotations

import re

from pydantic import ValidationError

from .extract_rules import dedupe
from .llm import LLM
from .schemas import Requirement, Section

PROMPT_VERSION = "llm-extract-v1"
UNGROUNDED_CONFIDENCE = 0.3

SYSTEM = """You extract insurance requirements from commercial contracts for an insurance carrier.
Return ONLY a JSON object: {"requirements": [ ... ]}. Each item:
{
  "line": one of general_liability | tech_eo | cyber | dno | epl | auto | workers_comp | umbrella | any,
  "kind": one of coverage_limit | additional_insured | waiver_of_subrogation | primary_noncontributory |
          carrier_rating | admitted_carrier | notice_of_cancellation,
  "value": {"amount": <number in USD>, "basis": "per_occurrence" | "per_claim" | "aggregate"} for coverage_limit,
           {"min_rating": "A-"} (A.M. Best letter only) for carrier_rating,
           {"days": <int>} for notice_of_cancellation,
           {} otherwise,
  "source_anchor": the exact anchor of the section it came from (e.g. "Section 9.2"),
  "source_quote": the shortest verbatim quote from that section that states the requirement,
  "confidence": 0.0-1.0, how sure you are this reading is right
}
Rules:
- One item per limit: "$1M per occurrence and $2M aggregate" is two items.
- Use "any" as line for carrier-level rules (rating, admitted status, notice).
- A ban on risk retention groups or non-admitted insurers is kind admitted_carrier.
- Professional liability means tech_eo. Excess liability means umbrella.
- source_quote must be copied exactly; never paraphrase.
- Lower confidence when wording is ambiguous, conditional, or refers to another document.
- Do not invent requirements. If there are none, return {"requirements": []}."""


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def build_user_prompt(sections: list[Section]) -> str:
    body = "\n\n".join(f"[{s.anchor}]\n{s.text}" for s in sections)
    return f"Contract sections:\n\n{body}"


def ground(item: dict, sections: list[Section]) -> tuple[str, str, bool]:
    """Return (anchor, quote, grounded). Accept the quote if it appears in the cited
    section, or failing that in any section (then use that section's anchor)."""
    quote = item.get("source_quote") or ""
    anchor = item.get("source_anchor") or ""
    q = _norm(quote)
    if not q:
        return anchor or "unknown", quote, False
    cited = next((s for s in sections if s.anchor == anchor), None)
    if cited and q in _norm(cited.text):
        return anchor, quote, True
    for s in sections:
        if q in _norm(s.text):
            return s.anchor, quote, True
    return anchor or "unknown", quote, False


def extract_requirements_llm(sections: list[Section], llm: LLM) -> tuple[list[Requirement], dict]:
    raw = llm.complete_json(SYSTEM, build_user_prompt(sections))
    items = raw.get("requirements", []) if isinstance(raw, dict) else []

    reqs: list[Requirement] = []
    stats = {"returned": len(items), "ungrounded": 0, "invalid": 0}
    for item in items:
        anchor, quote, grounded = ground(item, sections)
        conf = float(item.get("confidence", 0.5))
        if not grounded:
            stats["ungrounded"] += 1
            conf = min(conf, UNGROUNDED_CONFIDENCE)
        try:
            reqs.append(Requirement(
                line=item.get("line"), kind=item.get("kind"), value=item.get("value") or {},
                source_text=quote or "(no quote returned)", source_anchor=anchor,
                confidence=max(0.0, min(conf, 1.0)),
            ))
        except ValidationError:
            stats["invalid"] += 1  # unknown line/kind: dropped, counted, visible in events
    return dedupe(reqs), stats
