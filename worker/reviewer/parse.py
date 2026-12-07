"""Split contract text into anchored sections so every finding can cite its source."""
from __future__ import annotations

import re

from .schemas import Section

_HEADING = re.compile(r"^\s*(?:section\s+)?(\d+(?:\.\d+)*)[.)]?\s+", re.IGNORECASE)


def parse_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    for i, block in enumerate(blocks, start=1):
        m = _HEADING.match(block)
        anchor = f"Section {m.group(1)}" if m else f"Paragraph {i}"
        sections.append(Section(anchor=anchor, text=" ".join(block.split())))
    return sections


def split_sentences(text: str) -> list[str]:
    # Only split after a lowercase letter, digit or ")" so "A.M. Best" and "U.S." stay intact.
    parts = re.split(r"(?<=[a-z0-9)][;.])\s+(?=[A-Z(])", text)
    return [p.strip() for p in parts if p.strip()]
