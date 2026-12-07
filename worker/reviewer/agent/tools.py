"""The agent's tools.

The agent gathers evidence; it never decides compliance. `check_requirement` runs the
same deterministic code the pipeline uses, so the agent can see the verdict and explain it,
but the final status is always recomputed by code after the agent finishes.

Guardrails live in the tools: `record_requirement` rejects quotes that aren't in the
contract, unknown lines/kinds, malformed values and duplicates, and tells the agent why,
so it can correct itself on the next step.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError, field_validator

from ..compare import compare, finding_payload
from ..extract_llm import ground
from ..parse import split_sentences
from ..basis import quote_basis
from ..schemas import PolicyInput, Requirement, Section

LineT = Literal["general_liability", "tech_eo", "cyber", "dno", "epl", "auto", "workers_comp", "umbrella", "any"]
KindT = Literal["coverage_limit", "additional_insured", "waiver_of_subrogation", "primary_noncontributory",
                "carrier_rating", "admitted_carrier", "notice_of_cancellation", "other"]


@dataclass
class ToolContext:
    sections: list[Section]
    policy: PolicyInput | None
    requirements: list[Requirement] = field(default_factory=list)
    flags: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    sections_read: set[str] = field(default_factory=set)
    finished: bool = False
    final_notes: str = ""
    tokens: int = 0                   # counted per model call by the harness
    final_report: Optional[dict] = None   # validated FinishArgs
    plan: str = ""                    # the PLAN step's text
    planned: bool = False
    active_model: str = ""            # set by the fallback chain before each model call
    usage: dict = field(default_factory=dict)        # model -> {"input": n, "output": n, "reported_cost": $}
    cancelled: bool = False
    rejections_warned: bool = False
    dropped: list = field(default_factory=list)          # rejected items the agent chose not to fix
    resumed_from: int = 0             # requirements carried over from a crashed attempt
    self_review: bool = True          # first finish() returns a checklist instead of finishing
    self_reviewed: bool = False
    correct_basis: bool = True
    basis_corrections: list[dict] = field(default_factory=list)
    structured: bool = False
    publish: Callable[[str, dict], None] | None = None
    grounding: dict = field(default_factory=lambda: {"checked": 0, "verified": 0, "ungrounded": 0})

    def section(self, anchor: str) -> Optional[Section]:
        a = anchor.strip().lower()
        return next((s for s in self.sections if s.anchor.lower() == a), None)


# ---------- argument schemas (the model sees these as the tool signatures) ----------
class ReadSectionArgs(BaseModel):
    anchor: str = Field(description='Section anchor exactly as listed, e.g. "Section 9.2" or "Paragraph 4"')


class SearchArgs(BaseModel):
    query: str = Field(description="Words to look for, e.g. 'aggregate' or 'A.M. Best' or 'notice'")


_EMPTY = {"", "none", "null", "n/a", "na", "-"}


class RecordArgs(BaseModel):
    """Lenient on purpose: models often fill fields that don't apply ("basis": "none", "amount": 0).
    Fields that don't apply to the kind are ignored instead of rejected; only the fields the kind
    needs are checked. (In a real run, strict enums here cost the agent 14 wasted steps.)"""

    line: LineT = Field(description="Coverage line; use 'any' for carrier-level rules (rating, admitted, notice)")
    kind: KindT
    amount: Optional[Any] = Field(None, description="USD amount as a number. coverage_limit only; omit otherwise")
    basis: Optional[Any] = Field(None, description="per_occurrence | per_claim | aggregate. coverage_limit only; omit otherwise")
    min_rating: Optional[Any] = Field(None, description="A.M. Best rating as written, e.g. 'A-' or 'A- VII'. carrier_rating only")
    days: Optional[Any] = Field(None, description="Number of days. notice_of_cancellation only")
    state: Optional[str] = Field(None, description="admitted_carrier only: the state the insurer must be admitted in, e.g. 'New York'")
    description: Optional[str] = Field(None, description="kind 'other' only: the obligation in plain words")
    anchor: str = Field(description="Section the requirement is in")
    quote: str = Field(description="Shortest exact quote from that section that states the requirement")
    confidence: float = Field(0.8, ge=0, le=1, description="How sure you are of this reading")

    @field_validator("amount", "basis", "min_rating", "days", "state", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        return None if isinstance(v, str) and v.strip().lower() in _EMPTY else v


class RecordItem(BaseModel):
    """One requirement inside a batch. Kept loose on purpose so one bad item can't fail the whole
    batch: each item is validated on its own and gets its own OK / REJECTED line."""
    line: str = Field(description="general_liability | tech_eo | cyber | dno | epl | auto | workers_comp | umbrella | any")
    kind: str = Field(description="coverage_limit | additional_insured | waiver_of_subrogation | primary_noncontributory | carrier_rating | admitted_carrier | notice_of_cancellation | other")
    amount: Optional[Any] = Field(None, description="coverage_limit only: dollars as a number")
    basis: Optional[Any] = Field(None, description="coverage_limit only: per_occurrence | per_claim | aggregate")
    min_rating: Optional[Any] = Field(None, description="carrier_rating only, as written: 'A-' or 'A- VII'")
    days: Optional[Any] = Field(None, description="notice_of_cancellation only")
    state: Optional[str] = Field(None, description="admitted_carrier only: state the insurer must be admitted in")
    description: Optional[str] = Field(None, description="other only: the obligation in plain words")
    anchor: str = Field(description="Section the requirement is in")
    quote: str = Field(description="Shortest exact quote that states the requirement")
    confidence: float = Field(0.8, description="0-1")


class RecordBatchArgs(BaseModel):
    items: list[RecordItem] = Field(description="Every requirement to record, e.g. all of them at once")

    @field_validator("items", mode="before")
    @classmethod
    def _parse_string(cls, v):
        """Small models often send the list as a JSON string (seen with Nemotron Nano): parse it
        instead of failing the whole call. Also accepts {"items": [...]} nested once more."""
        if isinstance(v, str):
            import json
            try:
                v = json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"items must be a JSON list of objects; the string could not be parsed ({e.msg})") from None
        if isinstance(v, dict) and isinstance(v.get("items"), list):
            v = v["items"]
        if isinstance(v, dict):
            v = [v]
        return v


class CheckArgs(BaseModel):
    requirement_ids: list[int] = Field(description="Ids returned by record_requirement; check several at once")


class FlagArgs(BaseModel):
    anchor: str
    reason: str = Field(description="What in the CONTRACT is ambiguous or conditional, and what a human should decide")
    requirement_ids: Optional[list[int]] = Field(None, description="Recorded ids this flag is about. Omit only when "
                                                 "nothing in that section could be recorded")


class FinishArgs(BaseModel):
    """The agent's final report, validated: the requirements themselves are already structured
    (recorded one by one); this is the summary around them."""
    notes: str = Field(description="One or two sentences: what you found and anything a reviewer should know")
    sections_with_requirements: list[str] = Field(default_factory=list, description="Anchors you recorded requirements from")
    sections_without_requirements: list[str] = Field(default_factory=list,
                                                      description="Insurance-related anchors you read that have no requirement")
    open_questions: list[str] = Field(default_factory=list, description="What a human reviewer should look at, if anything")

    @field_validator("sections_with_requirements", "sections_without_requirements", "open_questions", mode="before")
    @classmethod
    def _listify(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            import json
            try:
                parsed = json.loads(v)
                return parsed if isinstance(parsed, list) else [str(parsed)]
            except json.JSONDecodeError:
                return [p.strip() for p in v.split(",") if p.strip()]
        return v


RATINGS = {"A++", "A+", "A", "A-", "B++", "B+", "B", "B-", "C++", "C+", "C", "C-", "D"}


def _num(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) or None
    m = re.search(r"[\d,.]+", str(v))
    try:
        n = float(m.group(0).replace(",", "")) if m else None
    except ValueError:
        return None
    if n and re.search(r"\b(m|mm|million)\b", str(v), re.I):
        n *= 1_000_000
    return n or None


def _short_req(i: int, r: Requirement) -> str:
    v = r.value
    if r.kind == "coverage_limit":
        return f"#{i} {r.line} {v.get('basis')} {'at least ' if v.get('floor') else ''}${v.get('amount', 0):,.0f}"
    if r.kind == "carrier_rating":
        return f"#{i} rating {v.get('min_rating')}" + (f" {v['min_size']}" if v.get("min_size") else "")
    if r.kind == "admitted_carrier":
        return f"#{i} " + ("no risk retention groups" if v.get("no_rrg") else f"admitted in {v['state']}" if v.get("state") else "admitted_carrier")
    if r.kind == "notice_of_cancellation":
        return f"#{i} notice {v.get('days')}d"
    if r.kind == "other":
        return f"#{i} other: {v.get('description', '')[:60]}"
    return f"#{i} {r.kind}" + ("" if r.line == "any" else f" ({r.line})")


_CHECK = [
    ("coverage_limit", "limits: every line named, and both per occurrence/claim AND aggregate where the contract gives both"),
    ("additional_insured", "additional insured"),
    ("waiver_of_subrogation", "waiver of subrogation"),
    ("primary_noncontributory", "primary and non-contributory"),
    ("carrier_rating", "insurer rating (A.M. Best)"),
    ("admitted_carrier", "admitted / licensed insurer, or a ban on risk retention groups"),
    ("notice_of_cancellation", "notice of cancellation"),
    ("other", "anything none of these express: statutory coverage, a tail period after the contract ends"),
]


def _what(kw: dict) -> str:
    """Short name of an attempted item, so a REJECTED reply can't be matched to the wrong item."""
    parts = [str(kw.get("line", "?")), str(kw.get("kind", "?"))]
    for k in ("basis", "amount", "min_rating", "days", "state"):
        v = kw.get(k)
        if v not in (None, "", "none", "null"):
            parts.append(f"${_num(v):,.0f}" if k == "amount" and _num(v) else str(v))
    return " ".join(parts)


def _suggest_quote(ctx: "ToolContext", anchor: str, quote: str, kw: dict) -> str | None:
    """The fragment of the cited section closest to what the model tried to quote (split on / ; , .)."""
    sec = ctx.section(anchor) or next((s for s in ctx.sections if quote[:20].lower() in s.text.lower()), None)
    if not sec:
        return None
    words = set(re.findall(r"[a-z0-9$]+", quote.lower()))
    for k in ("basis", "min_rating"):
        if kw.get(k):
            words |= set(re.findall(r"[a-z0-9]+", str(kw[k]).lower().replace("_", " ")))
    frags = [f.strip() for f in re.split(r"\s*(?:/|;|\.\s|,\s|:\s)\s*", sec.text) if len(f.strip()) > 3]
    scored = sorted(((len(words & set(re.findall(r"[a-z0-9$]+", f.lower()))), -len(f), f) for f in frags), reverse=True)
    return scored[0][2][:200] if scored and scored[0][0] >= 2 else None


def _key(line, kind, value) -> tuple:
    if kind == "coverage_limit":
        return (line, kind, (value or {}).get("basis"), float(_num((value or {}).get("amount")) or 0))
    return (line, kind)


def open_rejections(ctx: "ToolContext") -> list[str]:
    """Items that were REJECTED and never recorded afterwards (the v0.7.2 DPA run lost two limits this way)."""
    have = {_key(r.line, r.kind, r.value) for r in ctx.requirements}
    out: list[str] = []
    for rej in ctx.rejected:
        kw = rej["args"]
        basis = str(kw.get("basis") or "").strip().lower().replace(" ", "_")
        key = _key(kw.get("line"), kw.get("kind"), {"basis": basis, "amount": kw.get("amount")})
        if key not in have:
            w = f"{_what(kw)} ({kw.get('anchor', '?')})"
            if w not in out:
                out.append(w)
    return out


_LINE_KINDS = [("additional_insured", "additional insured"), ("waiver_of_subrogation", "waiver of subrogation"),
               ("primary_noncontributory", "primary & non-contributory")]


def _checklist(ctx: "ToolContext") -> str:
    """Every requirement kind × every coverage line: what is recorded, and lines the contract
    mentions that have nothing recorded."""
    from ..extract_rules import LINE_PATTERNS
    reqs = ctx.requirements
    text = "\n".join(s.text for s in ctx.sections)
    mentioned = [name for name, pat in LINE_PATTERNS if pat.search(text)]
    lines_seen = list(dict.fromkeys([r.line for r in reqs if r.line != "any"] + mentioned))
    rows = []
    for line in lines_seen:
        bases = sorted({r.value.get("basis") for r in reqs if r.line == line and r.kind == "coverage_limit"})
        ends = " · ".join(f"{label} {'yes' if any(r.line == line and r.kind == k for r in reqs) else 'none'}"
                          for k, label in _LINE_KINDS)
        rows.append(f"- {line}: limits {', '.join(bases) if bases else 'NONE'} · {ends}")
    carrier = []
    for kind, label in [("carrier_rating", "rating"), ("admitted_carrier", "admitted / no RRG"),
                        ("notice_of_cancellation", "notice of cancellation"), ("other", "other")]:
        got = [_short_req(i, r).split(" ", 1)[1] for i, r in enumerate(reqs) if r.kind == kind]
        carrier.append(f"- {label}: {'; '.join(got) if got else 'none'}")
    pending = open_rejections(ctx)
    rej = ("\nREJECTED AND NEVER FIXED (record them now with the exact words):\n" + "\n".join(f"- {p}" for p in pending)
           if pending else "")
    return ("Compare with the contract ONCE. For each coverage line: is every limit the contract gives recorded "
            "(per occurrence/claim AND aggregate)? Is every endorsement it asks for recorded? Then the carrier-level "
            "rules. Record anything missing with record_requirements, flag only unclear CONTRACT wording, then call "
            "finish again.\nCoverage lines (recorded, or mentioned in the contract):\n" + ("\n".join(rows) or "- none") +
            "\nCarrier-level:\n" + "\n".join(carrier) + rej)


def _recorded(ctx: "ToolContext") -> str:
    return "; ".join(_short_req(i, r) for i, r in enumerate(ctx.requirements)) or "nothing yet"


def build_tools(ctx: ToolContext) -> list[StructuredTool]:
    def list_sections() -> str:
        """List every contract section with its anchor and the first words, to plan what to read."""
        return "\n".join(f"- {s.anchor}: {s.text[:90]}{'…' if len(s.text) > 90 else ''}" for s in ctx.sections)

    def read_section(anchor: str) -> str:
        """Read the full text of one section."""
        s = ctx.section(anchor)
        if not s:
            return f"ERROR: no section '{anchor}'. Valid anchors: {', '.join(x.anchor for x in ctx.sections)}"
        ctx.sections_read.add(s.anchor)
        return f"[{s.anchor}]\n{s.text}"

    def search_contract(query: str) -> str:
        """Find sentences containing the query words anywhere in the contract (case-insensitive)."""
        words = [w for w in re.findall(r"[\w.&$-]+", query.lower()) if len(w) > 1]
        hits = []
        for s in ctx.sections:
            for sent in split_sentences(s.text):
                low = sent.lower()
                if words and all(w in low for w in words):
                    hits.append(f"- {s.anchor}: {sent}")
        return "\n".join(hits[:12]) if hits else f"No sentence contains all of: {words}"

    def _record_one(kw: dict, recorded: list[dict]) -> str:
        kw = {k: v for k, v in kw.items() if v is not None}
        try:
            a = RecordArgs(**kw)
        except ValidationError as e:
            err = e.errors()[0]
            ctx.rejected.append({"args": kw, "problems": [str(err)]})
            return f"REJECTED ({_what(kw)}): {'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
        value: dict = {}
        problems = []
        basis_fix = None
        if a.kind == "coverage_limit":
            amount = _num(a.amount)
            basis = str(a.basis or "").strip().lower().replace(" ", "_").replace("-", "_")
            from_quote = quote_basis(a.quote, amount) if ctx.correct_basis else None
            if from_quote and from_quote != basis:
                basis_fix = {"from": basis or None, "to": from_quote, "anchor": a.anchor, "quote": a.quote}
                basis = from_quote
            floor = bool(re.search(r"greater of|whichever is (?:greater|higher)|not less than the greater", str(a.quote), re.I))
            if floor and not basis:
                basis = "per_claim"            # "the cyber limit shall be the greater of $5M or ..." names no basis
            if not amount:
                problems.append("coverage_limit needs amount as a number of dollars, e.g. 2000000")
            if basis not in ("per_occurrence", "per_claim", "aggregate"):
                problems.append("coverage_limit needs basis: per_occurrence, per_claim or aggregate")
            if a.line == "any":
                problems.append("coverage_limit needs a specific line, not 'any'")
            value = {"amount": amount, "basis": basis, **({"floor": True} if floor else {})}
        elif a.kind == "carrier_rating":
            from ..carrier_rules import split_rating
            r, size = split_rating(a.min_rating)
            if r and not size:                             # "A- VII" is often only in the quote
                m = re.search(re.escape(r) + r"\s*[/,]?\s*(?:class\s*)?([IVX]{1,4})\b", str(a.quote), re.I)
                size = split_rating(f"{r} {m.group(1)}")[1] if m else None
            if r not in RATINGS:
                problems.append(f"min_rating must be an A.M. Best letter rating like A- (got {a.min_rating!r})")
            value = {"min_rating": r, **({"min_size": size} if size else {})}
        elif a.kind == "admitted_carrier":
            from ..carrier_rules import bans_rrg, norm_state, state_in
            st = norm_state(a.state) or state_in(a.quote)
            if a.state and not st:
                problems.append(f"state {a.state!r} is not a US state name or code")
            value = {"no_rrg": True} if bans_rrg(a.quote) and not st else ({"state": st} if st else {})
        elif a.kind == "notice_of_cancellation":
            days = _num(a.days)
            if not days:                                   # "at least 30 days' prior written notice" in the quote
                m = re.search(r"(\d{1,3})\s*(?:\(\d{1,3}\)\s*)?(?:calendar\s+|business\s+)?days?", str(a.quote), re.I)
                days = float(m.group(1)) if m else None
            if not days:
                problems.append("notice_of_cancellation needs days as a number, e.g. 30")
            value = {"days": int(days or 0)}
        elif a.kind == "other":
            desc = (a.description or "").strip()
            from ..carrier_rules import licensing_value
            if len(desc) < 8 and licensing_value(a.quote) is None:
                problems.append("kind 'other' needs a description of the obligation in plain words")
            value = {"description": desc[:300]}
        # every other kind takes no value: anything the model put in amount/basis/... is ignored
        anchor, quote, grounded = ground({"source_anchor": a.anchor, "source_quote": a.quote}, ctx.sections)
        if ctx.publish:
            ctx.grounding["checked"] += 1
            ctx.grounding["verified" if grounded else "ungrounded"] += 1
            ctx.publish("/grounding", dict(ctx.grounding))
        if not grounded:
            hint = _suggest_quote(ctx, a.anchor, str(a.quote), kw)
            problems.append(f"quote not word-for-word in {a.anchor}" + (f'. The section says "{hint}": use exactly that'
                                                                          if hint else "; copy the exact words"))
        if problems:
            ctx.rejected.append({"args": kw, "problems": problems})
            return f"REJECTED ({_what(kw)}): " + "; ".join(problems)
        try:
            req = Requirement(line=a.line, kind=a.kind, value=value, source_text=quote,
                              source_anchor=anchor, confidence=a.confidence)
        except ValidationError as e:
            ctx.rejected.append({"args": kw, "problems": [str(e)]})
            return f"REJECTED ({_what(kw)}): {e.errors()[0]['msg']}"
        from ..carrier_rules import normalize_carrier_requirement
        req = normalize_carrier_requirement(req)
        if basis_fix:
            ctx.basis_corrections.append(basis_fix)
        for i, r in enumerate(ctx.requirements):
            r = normalize_carrier_requirement(r)
            if (r.line, r.kind, r.value) == (req.line, req.kind, req.value):
                recorded.append(finding_payload(i, r))
                return f"ALREADY RECORDED as {_short_req(i, r)}. Skip it."
        ctx.requirements.append(req)
        i = len(ctx.requirements) - 1
        row = finding_payload(i, req)
        recorded.append(row)
        if ctx.publish:
            ctx.publish(f"/requirements/{row['id']}", row)
        moved = f" (anchor corrected to {anchor})" if anchor != a.anchor else ""
        correction = f" (basis corrected from the quote to {basis_fix['to']})" if basis_fix else ""
        return f"OK {_short_req(i, req)}{moved}{correction}"

    def _record_output(items: list, batch: bool) -> str:
        recorded = []
        messages = [_record_one(item.model_dump() if isinstance(item, BaseModel) else dict(item), recorded)
                    for item in items]
        if ctx.structured:
            return json.dumps({"recorded": recorded, "errors": [m for m in messages if m.startswith("REJECTED")],
                               "messages": messages, "count": len(ctx.requirements)})
        if batch:
            lines = [f"item {i}: {message}" for i, message in enumerate(messages, 1)]
            lines.append(f"{len(ctx.requirements)} recorded in total.")
            return "\n".join(lines)
        return f"{messages[0]}. {len(ctx.requirements)} recorded."

    def record_requirement(**kw) -> str:
        """Record ONE insurance requirement. Prefer record_requirements to record many at once."""
        return _record_output([kw], False)

    def record_requirements(items: list) -> str:
        """Record MANY insurance requirements in one call. One item per limit:
        '$1M per occurrence and $2M aggregate' is two items. Each item gets its own OK / REJECTED result.
        Use each returned id for checking. Fix only the rejected items."""
        return _record_output(items, True)

    def list_recorded() -> str:
        """List every requirement recorded so far, with its id."""
        if ctx.structured:
            return json.dumps({"recorded": [finding_payload(i, r) for i, r in enumerate(ctx.requirements)]})
        return _recorded(ctx)

    def check_requirements(requirement_ids: list[str]) -> str:
        """Run the deterministic checker using only IDs returned by a record tool or list_recorded.
        A policy shortfall is expected evidence and does not require editing a recorded obligation."""
        ids = {f"req-{i + 1}": i for i in range(len(ctx.requirements))}
        unknown = [rid for rid in requirement_ids if rid not in ids]
        if unknown:
            return json.dumps({"errors": [f"Unknown IDs: {', '.join(unknown)}. Use list_recorded."], "results": []})
        findings = compare(ctx.requirements, ctx.policy, flags=ctx.flags)
        rows = [finding_payload(ids[rid], ctx.requirements[ids[rid]], findings[ids[rid]])
                for rid in dict.fromkeys(requirement_ids)]
        if ctx.publish:
            for row in rows:
                ctx.publish(f"/requirements/{row['id']}", row)
        return json.dumps({"results": rows})

    def flag_for_human(anchor: str, reason: str, requirement_ids: Optional[list[int]] = None) -> str:
        """Flag CONTRACT wording a human must interpret: conditional limits, formulas, references to
        documents you can't see. Not for a policy that falls short: the code decides that."""
        ids = [i for i in (requirement_ids or []) if 0 <= i < len(ctx.requirements)]
        if requirement_ids and not ids:
            return f"REJECTED: no recorded requirement has id {requirement_ids}. Use list_recorded."
        ctx.flags.append({"anchor": anchor, "reason": reason, **({"requirement_ids": ids} if ids else {})})
        return f"OK: flagged {anchor}" + (f" (ids {ids})" if ids else "") + " for a human."

    def finish(notes: str, sections_with_requirements: Optional[list] = None,
               sections_without_requirements: Optional[list] = None, open_questions: Optional[list] = None) -> str:
        """Call once every requirement is recorded or flagged. The first call returns a self-review
        checklist; after checking it, call finish again."""
        unread = [s.anchor for s in ctx.sections if s.anchor not in ctx.sections_read]
        if unread and not ctx.requirements:
            return f"NOT FINISHED: nothing recorded yet and unread sections: {', '.join(unread)}"
        if ctx.self_review and not ctx.self_reviewed:
            ctx.self_reviewed = True
            return "SELF-REVIEW (not finished yet). " + _checklist(ctx)
        pending = open_rejections(ctx)
        if pending and not ctx.rejections_warned:
            ctx.rejections_warned = True
            return ("NOT FINISHED: these items were REJECTED and never recorded: " + "; ".join(pending) +
                    ". Record them with the exact words from the contract, or call finish again to drop them.")
        ctx.dropped = pending
        ctx.finished, ctx.final_notes = True, notes
        ctx.final_report = FinishArgs(notes=notes, sections_with_requirements=sections_with_requirements,
                                      sections_without_requirements=sections_without_requirements,
                                      open_questions=open_questions).model_dump() | {"dropped_rejections": pending}
        warn = f" Note: never read {', '.join(unread)}." if unread else ""
        return f"OK: finished with {len(ctx.requirements)} requirements and {len(ctx.flags)} flags.{warn}"

    mk = StructuredTool.from_function
    return [
        mk(list_sections, name="list_sections"),
        mk(read_section, name="read_section", args_schema=ReadSectionArgs),
        mk(search_contract, name="search_contract", args_schema=SearchArgs),
        mk(record_requirements, name="record_requirements", args_schema=RecordBatchArgs),
        mk(record_requirement, name="record_requirement", args_schema=RecordArgs),
        mk(list_recorded, name="list_recorded"),
        *([mk(check_requirements, name="check_requirements")] if ctx.structured and ctx.policy is not None else []),
        mk(flag_for_human, name="flag_for_human", args_schema=FlagArgs),
        mk(finish, name="finish", args_schema=FinishArgs),      # the harness ends the loop once ctx.finished
    ]
