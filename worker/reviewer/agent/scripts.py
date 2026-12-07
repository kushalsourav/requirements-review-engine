"""Scripted agent runs for tests and for checking the UI offline.

These are NOT a model: they replay a fixed sequence of tool calls written for the sample
MSA contract. They are only used when a test passes them in, or when LLM_PROVIDER=scripted
is set explicitly, and the run is labelled "scripted-replay (not a model)".
"""
from __future__ import annotations

import itertools
import uuid

from langchain_core.messages import AIMessage

_ids = itertools.count(1)
REC = "record_requirement"


def _say(thought: str, *calls: tuple[str, dict], reasoning: str = "") -> AIMessage:
    kw = {"reasoning_content": reasoning} if reasoning else {}
    return AIMessage(id=f"msg_{uuid.uuid4().hex[:10]}", content=thought, additional_kwargs=kw,
                     tool_calls=[{"name": n, "args": a, "id": f"call_{next(_ids)}"} for n, a in calls],
                     usage_metadata={"input_tokens": 1400, "output_tokens": 220, "total_tokens": 1620})


def msa_script() -> list[AIMessage]:
    """What a well-behaved model does: a plan, one batch, one fix, self-review (the 4th call is a
    deliberate quote fix, to show grounding)."""
    gl_occ = {"line": "general_liability", "kind": "coverage_limit", "amount": 1000000, "basis": "per_occurrence",
              "anchor": "Section 9.1", "quote": "not less than $1,000,000 per occurrence", "confidence": 0.95}
    gl_agg_bad = {"line": "general_liability", "kind": "coverage_limit", "amount": 2000000, "basis": "aggregate",
                  "anchor": "Section 9.1", "quote": "$2,000,000 general aggregate", "confidence": 0.9}
    return [
        _say("Plan, by section:\n"
             "- 9.1 General Liability: $1M per occurrence, $2M aggregate; additional insured; primary & non-contributory\n"
             "- 9.2 Tech E&O: $3M per claim, $3M aggregate\n"
             "- 9.3 Cyber: $2M per claim\n"
             "- 9.4 carrier: A.M. Best A- VII or better; admitted in New York; no risk retention groups\n"
             "- 9.5 30 days' notice of cancellation",
             reasoning="Read all five subsections first; 9.1 and 9.4 each hold several obligations."),
        _say("Recording everything in the contract in one batch: General Liability limits and endorsements (9.1), "
             "Tech E&O (9.2), Cyber (9.3), the insurer rules in 9.4 and the 30-day notice in 9.5.",
             ("record_requirements", {"items": [
                 gl_occ, gl_agg_bad,
                 {"line": "general_liability", "kind": "additional_insured", "anchor": "Section 9.1",
                  "quote": "Customer shall be named as an additional insured", "confidence": 0.93},
                 {"line": "general_liability", "kind": "primary_noncontributory", "anchor": "Section 9.1",
                  "quote": "such coverage shall be primary and non-contributory", "confidence": 0.92},
                 {"line": "tech_eo", "kind": "coverage_limit", "amount": 3000000, "basis": "per_claim",
                  "anchor": "Section 9.2", "quote": "$3,000,000 per claim", "confidence": 0.95},
                 {"line": "tech_eo", "kind": "coverage_limit", "amount": 3000000, "basis": "aggregate",
                  "anchor": "Section 9.2", "quote": "$3,000,000 aggregate", "confidence": 0.94},
                 {"line": "cyber", "kind": "coverage_limit", "amount": 2000000, "basis": "per_claim",
                  "anchor": "Section 9.3", "quote": "$2,000,000 per claim", "confidence": 0.93},
                 {"line": "any", "kind": "carrier_rating", "min_rating": "A- VII", "anchor": "Section 9.4",
                  "quote": "A.M. Best rating of A- VII or better", "confidence": 0.95},
                 {"line": "any", "kind": "admitted_carrier", "basis": "none", "amount": 0, "anchor": "Section 9.4",
                  "quote": "Policies issued by risk retention groups are not acceptable", "confidence": 0.93},
                 {"line": "any", "kind": "notice_of_cancellation", "days": "30", "anchor": "Section 9.5",
                  "quote": "at least 30 days' prior written notice of cancellation", "confidence": 0.94}]}),
             reasoning="9.1 bundles four obligations; each limit is its own item. 9.4's RRG ban is the admitted-carrier rule."),
        _say("Item 2 was rejected because I paraphrased the aggregate wording. Resending just that item with the exact words.",
             ("record_requirements", {"items": [dict(gl_agg_bad, quote="$2,000,000 in the aggregate", confidence=0.95)]})),
        _say("9.4 also requires insurers admitted in New York: a separate requirement from the risk retention group ban.",
             ("record_requirement", {"line": "any", "kind": "admitted_carrier", "state": "New York", "anchor": "Section 9.4",
                                     "quote": "insurers admitted to do business in the State of New York", "confidence": 0.9})),
        _say("All requirements recorded. Finishing.",
             ("finish", {"notes": "draft"})),
        _say("Self-review: limits for GL, E&O and Cyber are all recorded with both bases where given; AI and "
             "primary & non-contributory recorded; no waiver of subrogation in this contract; rating with size class VII, admitted in New York, the RRG ban and "
             "30-day notice recorded; nothing that needs 'other'. Finishing.",
             ("finish", {"notes": "11 requirements. Gaps: Tech E&O limits ($2M vs $3M), no primary & non-contributory "
                                  "endorsement, unrated carrier, and the contract bans risk retention groups."})),
    ]
