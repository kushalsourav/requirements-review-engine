"""Carrier-level details the contract can ask for: A.M. Best size class, the state an insurer must
be admitted in, and a ban on risk retention groups. Shared by the agent's tools, the rules
extractor and the policy check."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .schemas import Requirement

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]

STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA", "colorado": "CO",
    "connecticut": "CT", "delaware": "DE", "district of columbia": "DC", "florida": "FL", "georgia": "GA",
    "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD", "massachusetts": "MA",
    "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
    "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM",
    "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
_CODES = set(STATES.values())
_STATE_RE = re.compile(r"\b(?:state|commonwealth) of (" + "|".join(sorted(STATES, key=len, reverse=True)) + r")\b", re.I)
_LICENSED_IN = re.compile(r"\blicensed (?:to (?:do|transact) (?:insurance )?business )?in\s+", re.I)
_STATE_NAME = re.compile(r"(?:the )?(" + "|".join(sorted(STATES, key=len, reverse=True)) + r")\b", re.I)
_STATE_CODE = re.compile(r"([A-Z]{2})\b")
_RRG_RE = re.compile(r"risk retention", re.I)
_SIZE_RE = re.compile(r"\b(?:class\s*)?(XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b")


def norm_state(text: str | None) -> str | None:
    """'New York' / 'State of New York' / 'NY' -> 'NY'."""
    if not text:
        return None
    t = text.strip()
    if t.upper() in _CODES:
        return t.upper()
    m = _STATE_RE.search(t)
    if m:
        return STATES[m.group(1).lower()]
    return STATES.get(t.lower().removeprefix("the ").removeprefix("state of ").strip())


def _licensed_state(jurisdiction: str) -> str | None:
    prefix = re.match(r"(?:the )?(?:state|commonwealth) of ", jurisdiction, re.I)
    if prefix:
        jurisdiction = jurisdiction[prefix.end():]
    if name := _STATE_NAME.match(jurisdiction):
        return STATES[name.group(1).lower()]
    if code := _STATE_CODE.match(jurisdiction):
        return norm_state(code.group(1))
    return None


def state_in(text: str) -> str | None:
    if licensed := _LICENSED_IN.search(text or ""):
        return _licensed_state(text[licensed.end():])
    m = _STATE_RE.search(text or "")
    return STATES[m.group(1).lower()] if m else None


def licensing_value(quote: str) -> dict | None:
    """Extract an explicit licensing obligation from the quoted wording."""
    m = _LICENSED_IN.search(quote)
    if not m:
        return None
    jurisdiction = quote[m.end():]
    if state := _licensed_state(jurisdiction):
        return {"state": state}
    if re.match(r"(?:the )?(?:state|commonwealth)\b", jurisdiction, re.I):
        return {}
    return None


_CLAIMS_MADE = {"cyber", "tech_eo", "dno", "epl"}
_GREATER_OF = re.compile(r"greater of|whichever is (?:greater|higher)", re.I)


def floor_from_other(req: Requirement) -> Requirement | None:
    """An "other" that is really a floored limit ("the cyber limit … the greater of $5,000,000 or two times
    the annual fees") becomes a coverage_limit with floor, so code can at least check the floor.
    (Nemotron recorded the DPA's §12.2 as "other" while the rules read it as a $5M floor, and the two
    showed up as separate rows.)"""
    if req.line in ("any", None) or not _GREATER_OF.search(req.source_text or ""):
        return None
    from .extract_rules import _amounts
    amounts = _amounts(req.source_text)
    if not amounts:
        return None
    basis = "per_claim" if req.line in _CLAIMS_MADE else "per_occurrence"
    return req.model_copy(update={"kind": "coverage_limit", "value": {"amount": amounts[0][0], "basis": basis, "floor": True}})


def normalize_carrier_requirement(req: Requirement) -> Requirement:
    if req.kind != "other":
        return req
    floored = floor_from_other(req)
    if floored is not None:
        return floored
    value = licensing_value(req.source_text)
    if value is None:
        return req
    return req.model_copy(update={"line": "any", "kind": "admitted_carrier", "value": value})


def bans_rrg(text: str) -> bool:
    return bool(_RRG_RE.search(text or ""))


def split_rating(text: str | None) -> tuple[str | None, str | None]:
    """'A- VII' -> ('A-', 'VII');  'A-/VIII' -> ('A-', 'VIII');  'A' -> ('A', None)."""
    if not text:
        return None, None
    t = str(text).strip().upper().replace("/", " ").replace(",", " ")
    parts = t.split()
    letter = parts[0] if parts else None
    size = None
    for p in parts[1:]:
        p = p.removeprefix("CLASS")
        if p in ROMAN:
            size = p
    return letter, size


def size_meets(actual: str, minimum: str) -> bool:
    return ROMAN.index(actual.upper()) >= ROMAN.index(minimum.upper())


def is_rrg(carrier) -> bool:
    flag = getattr(carrier, "risk_retention_group", None)
    return bool(flag) if flag is not None else bans_rrg(carrier.name)
