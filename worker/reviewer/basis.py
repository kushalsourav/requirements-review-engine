"""Ground limit bases in the contract wording."""
import re

_MARKERS = re.compile(r"\b(?:(?:per|each)\s+(claim|occurrence)|(?:annual|general)\s+(aggregate)|(aggregate))\b", re.I)
_AMOUNT = re.compile(r"(?:USD\s*|\$\s*)([\d,]+(?:\.\d+)?)\s*(million\b|[mk]\b)?", re.I)
_BASES = {"claim": "per_claim", "occurrence": "per_occurrence", "aggregate": "aggregate"}


def quote_basis(quote: str, amount: float | None = None) -> str | None:
    markers = list(_MARKERS.finditer(quote))
    bases = {_BASES[next(g for g in m.groups() if g).lower()] for m in markers}
    if len(bases) <= 1:
        return next(iter(bases), None)
    if amount is None:
        return None
    amounts = list(_AMOUNT.finditer(quote))
    candidates = set()
    for i, token in enumerate(amounts):
        value = float(token[1].replace(",", "")) * {"m": 1e6, "million": 1e6, "k": 1e3, "": 1}[(token[2] or "").lower()]
        if value != amount:
            continue
        end = amounts[i + 1].start() if i + 1 < len(amounts) else len(quote)
        local = {_BASES[next(g for g in m.groups() if g).lower()] for m in markers if token.end() <= m.start() < end}
        if len(local) != 1:
            return None
        candidates.update(local)
    return next(iter(candidates)) if len(candidates) == 1 else None



def comparable_basis(value: str | None) -> str | None:
    return "per_event" if value in ("per_claim", "per_occurrence") else value
