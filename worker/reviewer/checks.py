"""Two model checks around the human review. Neither decides anything:

- audit (after compare, before the review pause): lists contract obligations that have no finding.
  Each one goes through the same record tool as the agent (fields checked, quote verified word for
  word) and is added with origin "audit", which sends it to the reviewer (rule R1.audit).
- verify (after the reviewer's answers, before summarize): reads each answer against the contract
  quote and the policy data and reports answers that look wrong. The run then asks the reviewer
  once more about those items only; the reviewer's answer stands.

Both ask for a JSON answer. Audit retries once after a failed call or malformed answer.
Check failures are recorded without aborting the review."""
from __future__ import annotations

import json
import logging
import os
import re
import time

from .compare import check
from .schemas import PolicyInput, Requirement, Section, dump_policy

log = logging.getLogger("reviewer.checks")

AUDIT_SYSTEM = """You audit the output of an insurance requirements extraction. You get the contract and
the requirements already recorded. List every insurance obligation in the contract that is NOT in the
recorded list. Never repeat a recorded one in other words; an empty list is a good answer.

Each missing item has: line (general_liability | tech_eo | cyber | dno | epl | auto | workers_comp |
umbrella | any), kind (coverage_limit | additional_insured | waiver_of_subrogation |
primary_noncontributory | carrier_rating | admitted_carrier | notice_of_cancellation | other), the
fields its kind needs (coverage_limit: amount in dollars + basis per_occurrence|per_claim|aggregate;
carrier_rating: min_rating as written; notice_of_cancellation: days; admitted_carrier: state if named;
other: description), anchor (the section label as given) and quote (the shortest exact words from
that section).

Answer with JSON only, no prose: {"missing": [ ... ]}"""

VERIFY_SYSTEM = """A human reviewer answered items of an insurance requirements review. For each answer,
check it against the contract quote and the policy data given. Report ONLY answers that look wrong,
with a short concrete reason that cites the policy data or the contract words (for example: "the
policy's general_liability coverage lists additional_insured in endorsements"). Do not report an
answer that is consistent with the data, and do not report "leave open" answers unless the data
clearly settles them.

Answer with JSON only, no prose:
{"concerns": [{"index": <item index>, "suggested": "met|not_met|needs_human|not_a_requirement", "reason": "..."}]}"""


def _model(cfg: dict, key: str, session: str | None):
    if cfg.get(key):
        return cfg[key]()
    if cfg.get("check_model_factory"):
        return cfg["check_model_factory"]()
    from .llm import configured_provider

    provider = configured_provider()
    if not provider or provider == "scripted":
        return None
    from .agent.models import get_chat_model
    return get_chat_model(session_id=session)


def _json(text: str) -> dict | None:
    """First JSON object in the text (models wrap it in prose or ``` fences)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def invoke_check(model, name: str, stage: str, cfg: dict, messages):
    """Optional observation of auxiliary calls for evaluation accounting."""
    msg = None
    started = time.perf_counter()
    try:
        msg = model.invoke(messages)
        return msg
    finally:
        if record := cfg.get("auxiliary_recorder"):
            try:
                record(stage, name, messages, msg, round((time.perf_counter() - started) * 1000))
            except Exception as exc:
                log.warning("could not record %s call: %s", stage, type(exc).__name__)
        if observe := cfg.get("observe_model_call"):
            try:
                observe(stage, name, msg)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not record %s model usage: %s", stage, exc)


def _ask(model, name: str, stage: str, cfg: dict, system: str, user: str) -> tuple[dict | None, str, dict]:
    from langchain_core.messages import HumanMessage, SystemMessage
    msg = invoke_check(model, name, stage, cfg, [SystemMessage(system), HumanMessage(user)])
    text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
    return _json(text), text, (getattr(msg, "usage_metadata", None) or {})


def _enabled(name: str) -> bool:
    return os.environ.get(name, "on").lower() not in ("off", "0", "false")


# ---------------------------------------------------------------- audit
def audit(sections: list[Section], policy: PolicyInput, requirements: list[Requirement], cfg: dict,
          session: str | None = None) -> tuple[list[Requirement], dict]:
    """Returns (requirements to add, stats)."""
    if not _enabled("AUDIT"):
        return [], {"ok": False, "skipped": "AUDIT=off"}
    try:
        got = _model(cfg, "audit_model_factory", session)
    except Exception as e:  # noqa: BLE001
        log.warning("audit model unavailable: %s", e)
        return [], {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    if not got:
        return [], {"ok": False, "skipped": "no model configured"}
    model, name = got
    from .agent.tools import ToolContext, _short_req, build_tools
    recorded = "\n".join(_short_req(i, r) + f" ({r.source_anchor})" for i, r in enumerate(requirements)) or "nothing"
    contract = "\n\n".join(f"[{s.anchor}]\n{s.text}" for s in sections)
    user = f"CONTRACT:\n{contract}\n\nALREADY RECORDED:\n{recorded}"
    failures = []
    token_counts = []
    should_cancel = cfg.get("should_cancel")
    for system in (AUDIT_SYSTEM, AUDIT_SYSTEM + '\n\nJSON only. Return {"missing": []} if there are no omissions.'):
        if failures and should_cancel and should_cancel():
            from .errors import Cancelled

            raise Cancelled("cancelled by user before the audit retry")
        try:
            data, text, usage = _ask(model, name, "audit", cfg, system, user)
        except Exception as e:  # noqa: BLE001
            log.warning("audit model failed: %s", e)
            failures.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        if usage.get("total_tokens") is not None:
            token_counts.append(usage["total_tokens"])
        if isinstance(data, dict) and isinstance(data.get("missing"), list):
            break
        failures.append({"error": "answer was not the JSON asked for", "raw": text[:500]})
    else:
        return [], {"ok": False, "model": name, "attempts": len(failures),
                    "failures": failures, **failures[-1]}

    # same validation as the agent's own tool: fields checked, quote verified, duplicates refused
    ctx = ToolContext(sections=sections, policy=policy, requirements=list(requirements))
    record = next(t for t in build_tools(ctx) if t.name == "record_requirement")
    results = []
    for item in data["missing"][:15]:
        if not isinstance(item, dict):
            continue
        args = {k: item.get(k) for k in ("line", "kind", "amount", "basis", "min_rating", "days", "state",
                                         "description", "anchor", "quote") if item.get(k) is not None}
        args.setdefault("confidence", 0.8)
        try:
            results.append(str(record.invoke(args)))
        except Exception as e:  # noqa: BLE001 — a malformed item is skipped, not fatal
            results.append(f"REJECTED: {type(e).__name__}")
    added = [r.model_copy(update={"origin": "audit"}) for r in ctx.requirements[len(requirements):]]
    return added, {"ok": True, "model": name, "proposed": len(data["missing"]), "added": len(added),
                   "results": results, "tokens": sum(token_counts) if token_counts else None,
                   "attempts": len(failures) + 1, "failures": failures}


# ---------------------------------------------------------------- verify
def verify(requirements: list[Requirement], policy: PolicyInput, human: dict, cfg: dict,
           describe, session: str | None = None) -> tuple[list[dict], dict]:
    """human: {index: {"decision", "note"}}. Returns (concerns, stats). A concern only counts if it
    names an answered item and suggests a different decision."""
    if not _enabled("VERIFY"):
        return [], {"ok": False, "skipped": "VERIFY=off"}
    answered = {int(k): v for k, v in human.items()}
    if not answered:
        return [], {"ok": False, "skipped": "no answers"}
    try:
        got = _model(cfg, "verify_model_factory", session)
    except Exception:  # noqa: BLE001
        got = None
    if not got:
        return [], {"ok": False, "skipped": "no model configured"}
    model, name = got
    lines = []
    for i, a in sorted(answered.items()):
        r = requirements[i]
        status, reason, _ = check(r, policy)
        lines.append(json.dumps({"index": i, "requirement": describe(r), "line": r.line, "kind": r.kind,
                                 "anchor": r.source_anchor, "contract_quote": r.source_text,
                                 "code_check": f"{status}: {reason}", "reviewer_answer": a["decision"],
                                 "reviewer_note": a.get("note", "")}))
    user = f"POLICY DATA:\n{json.dumps(dump_policy(policy), indent=1)}\n\nANSWERS:\n" + "\n".join(lines)
    try:
        data, text, usage = _ask(model, name, "verify", cfg, VERIFY_SYSTEM, user)
    except Exception as e:  # noqa: BLE001
        log.warning("verify model failed: %s", e)
        return [], {"ok": False, "model": name, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    if not isinstance(data, dict) or not isinstance(data.get("concerns"), list):
        return [], {"ok": False, "model": name, "error": "answer was not the JSON asked for", "raw": text[:500]}
    ok_decisions = {"met", "not_met", "needs_human", "not_a_requirement"}
    concerns = []
    for c in data["concerns"]:
        try:
            i = int(c.get("index"))
        except (TypeError, ValueError, AttributeError):
            continue
        sug = str(c.get("suggested", "")).strip()
        if i in answered and sug in ok_decisions and sug != answered[i]["decision"] and str(c.get("reason", "")).strip():
            concerns.append({"index": i, "suggested": sug, "reason": str(c["reason"])[:400],
                             "previous": answered[i]["decision"]})
    return concerns, {"ok": True, "model": name, "concerns": len(concerns), "tokens": usage.get("total_tokens")}
