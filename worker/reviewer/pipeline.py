"""LangGraph pipeline: parse → extract → ground → compare (+gate) → review → summarize.

`review` is the human-review pause: when some findings need a person (decisions.Decision.asks_human)
and the run has a checkpointer, the graph calls interrupt() and stops. The worker stores nothing
extra: the checkpoint holds the whole state. A resume job continues with the reviewer's answers,
which the decision module records under rule R0.human.

Every node reports a timed event through `emit`, which the worker writes to
review_events. That table is both the audit trail and what the demo UI animates.

EXTRACTOR=agent | llm | rules  (default: agent when LLM_PROVIDER is set, otherwise rules)
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Callable, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from . import extract_llm
from .carrier_rules import normalize_carrier_requirement
from .compare import CONFIDENCE_THRESHOLD, check, compare
from .crosscheck import new_audit_items, reconcile, remap_flags, shadow_index
from .decisions import decide_requirement, decide_review
from .extract_rules import extract_requirements
from .llm import configured_provider
from .parse import parse_sections
from .schemas import Finding, PolicyInput, Requirement, Section, parse_policy

RULES_VERSION = "rules-v1"
log = logging.getLogger("reviewer.pipeline")
Emit = Callable[..., None]


def _noop(*_a, **_k):
    pass


class ReviewState(TypedDict, total=False):
    contract_text: str
    policy: PolicyInput
    sections: list[Section]
    requirements: list[Requirement]
    extract_stats: dict
    flags: list[dict]
    human: dict                    # {requirement index (str): {"decision", "note"}} from the reviewer
    extractor: str
    prompt_version: str
    findings: list[Finding]
    summary: dict
    status: str
    evaluator: dict
    live_eval: dict
    report_rows: list[dict]
    report: dict                   # written by the report agent after the code decided
    audit: dict                    # audit model stats (after compare)
    concerns: list[dict]           # verify model: reviewer answers that look wrong
    verified: bool                 # verify ran (once)
    reverified: bool               # the reviewer saw the concerns (second, last round)


def _emit(config: RunnableConfig) -> Emit:
    return (config.get("configurable") or {}).get("emit", _noop)


def _start(config: RunnableConfig, stage: str) -> None:
    """STEP_STARTED for sinks that support it (AguiSink); plain callables are ignored.
    Every stage start is also a cancellation point."""
    should_cancel = (config.get("configurable") or {}).get("should_cancel")
    if should_cancel and should_cancel():
        from .errors import Cancelled
        raise Cancelled(f"cancelled by user before {stage}")
    start = getattr(_emit(config), "start", None)
    if start:
        start(stage)


def _extractor_choice() -> str:
    explicit = os.environ.get("EXTRACTOR")
    if explicit:
        return explicit.lower()
    return "agent" if configured_provider() else "rules"


def _legacy(config: RunnableConfig) -> bool:
    return bool((config.get("configurable") or {}).get("legacy_review", False))


def _parse(state: ReviewState, config: RunnableConfig) -> ReviewState:
    _start(config, "parse")
    t = time.perf_counter()
    sections = parse_sections(state["contract_text"])
    _emit(config)("parse", detail={"sections": len(sections), "anchors": [s.anchor for s in sections][:12]},
                  duration_ms=(time.perf_counter() - t) * 1000)
    return {"sections": sections}


def _hint(err: dict) -> str | None:
    """Turn common provider errors into a one-line fix."""
    status = err.get("status")
    text = json.dumps(err.get("body") or "") + " " + str(err.get("message", ""))
    low = text.lower()
    body = err.get("body")
    provider_msg = body.get("message") if isinstance(body, dict) else None
    if "unavailable for free" in low or "use this slug" in low:
        return f"Provider says: {provider_msg or err.get('message')} → set LLM_MODEL in .env to another :free model."
    if "data policy" in low or "privacy" in low:
        return "OpenRouter blocks this free model under your privacy settings: openrouter.ai/settings/privacy → allow free endpoints that log prompts."
    if status == 404 or "no endpoints found" in low or "not found" in low:
        return (f"Provider says: {provider_msg}" if provider_msg else "Model id not found.") + " Check LLM_MODEL against the provider's model list."
    if status in (401, 403) or "api key" in low or "unauthorized" in low:
        return "API key missing or invalid. Check the key in .env and restart the worker."
    if status == 429 or "rate" in low:
        return "Rate limited (common on free tiers). Wait a minute or use another model."
    if "no json" in low or "invalid json" in low:
        return "Model answered but not in JSON. See raw_preview; try a larger model."
    return None


def _extract(state: ReviewState, config: RunnableConfig) -> ReviewState:
    _start(config, "extract")
    emit, t = _emit(config), time.perf_counter()
    cfg = config.get("configurable") or {}
    llm_factory, agent_factory = cfg.get("llm_factory"), cfg.get("agent_model_factory")
    llm_error = None
    if agent_factory or (_extractor_choice() == "agent" and not llm_factory):
        try:
            from .agent.harness import AGENT_VERSION, run_agent
            from .agent.models import get_chat_model
            from .agui import AguiSink
            from .agent.models import get_fallback_models
            rid = getattr(emit, "thread_id", None)
            session = f"review-{rid}" if rid else None
            model, name = agent_factory() if agent_factory else get_chat_model(session_id=session)
            fallbacks = cfg.get("fallback_factory", lambda: get_fallback_models(session))()
            if not _legacy(config):
                from .evaluator import identity, reserved_model
                reserved = reserved_model(cfg)
                if reserved and reserved != identity(name):
                    fallbacks = [(m, label) for m, label in fallbacks if identity(label) != reserved]
            sink = emit if hasattr(emit, "forward") else AguiSink(lambda e: None)
            out = run_agent(model, name, state["sections"], state["policy"], sink, fallbacks=fallbacks,
                            should_cancel=cfg.get("should_cancel"), recorder=cfg.get("recorder"),
                            progress=cfg.get("progress"), breaker=cfg.get("breaker"),
                            rules_crosscheck=_legacy(config), correct_basis=not _legacy(config), structured=not _legacy(config))
            stats = out["stats"]
            name = (stats.get("models_used") or [name])[-1]       # the model that actually answered
            emit("extract", status="ok" if stats["stop_reason"] == "finished" and not stats["cross_check_added"] else "warn",
                 detail={"extractor": f"agent · {name}", "requirements": stats["requirements"],
                         "cross_check_added": stats["cross_check_added"], "steps": stats["steps"],
                         "tool_calls": stats["tool_calls"], "tokens": stats["tokens"], "rejected": stats["rejected"],
                         "flags": len(stats["flags"]), "stop_reason": stats["stop_reason"],
                         "cost_usd": stats.get("cost_usd"), "resumed_from": stats.get("resumed_from", 0)},
                 duration_ms=(time.perf_counter() - t) * 1000)
            return {"requirements": out["requirements"], "extract_stats": {**stats, "returned": stats["requirements"],
                    "ungrounded": stats["rejected"]}, "extractor": f"agent · {name}", "prompt_version": AGENT_VERSION,
                    "flags": stats["flags"]}
        except Exception as exc:  # noqa: BLE001
            from .errors import Cancelled
            if isinstance(exc, Cancelled):
                raise                                   # a cancel is not an outage: no rules fallback
            from .llm import describe_error
            llm_error = describe_error(exc)
            llm_error["hint"] = _hint(llm_error) or ("The model may not support tool calling; try another model."
                                                     if "tool" in str(exc).lower() else None)
            log.warning("agent failed: %s", json.dumps(llm_error, default=str)[:4000])
    elif _extractor_choice() == "llm" or llm_factory:
        llm = None
        try:
            from .llm import get_llm
            llm = llm_factory() if llm_factory else get_llm()
            reqs, stats = extract_llm.extract_requirements_llm(state["sections"], llm)
            emit("extract", detail={"extractor": llm.name, "requirements": len(reqs), **stats,
                                    "llm": getattr(llm, "last_call", None)},
                 duration_ms=(time.perf_counter() - t) * 1000)
            return {"requirements": reqs, "extract_stats": stats, "extractor": llm.name,
                    "prompt_version": extract_llm.PROMPT_VERSION}
        except Exception as exc:  # noqa: BLE001 — fall back, never fail the review on an LLM outage
            from .llm import describe_error
            llm_error = describe_error(exc)
            if llm is not None:
                llm_error = {**getattr(llm, "last_call", {}), **llm_error}
            llm_error["hint"] = _hint(llm_error)
            log.warning("LLM extract failed: %s", json.dumps(llm_error, default=str)[:4000])
    reqs = extract_requirements(state["sections"])
    detail = {"extractor": "rules", "requirements": len(reqs)}
    if llm_error:
        detail.update(llm_error=llm_error, fallback=True)
    emit("extract", status="warn" if llm_error else "ok", detail=detail,
         duration_ms=(time.perf_counter() - t) * 1000)
    return {"requirements": reqs, "extract_stats": {}, "prompt_version": RULES_VERSION,
            "extractor": "rules (LLM fallback)" if llm_error else "rules"}


def _evaluator(state: ReviewState, config: RunnableConfig) -> ReviewState:
    if _legacy(config):
        return {}
    from .evaluator import read

    _start(config, "evaluator")
    cfg = config.get("configurable") or {}
    evt = _emit(config)
    result = read(state["sections"], evt, cfg)
    evt("evaluator", status="ok" if result["status"] == "available" else "skipped",
        detail={"model": result.get("model"), "reason": result.get("reason"), "requirements": len(result["requirements"]),
                "status": result["status"]})
    return {"evaluator": result}


def _ground(state: ReviewState, config: RunnableConfig) -> ReviewState:
    _start(config, "ground")
    stats = state.get("extract_stats") or {}
    if str(state.get("extractor", "")).startswith("rules"):
        _emit(config)("ground", status="skipped", detail={"reason": "rules quote the contract directly"})
    elif str(state.get("extractor", "")).startswith("agent"):
        _emit(config)("ground", status="warn" if stats.get("rejected") else "ok",
                      detail={**(stats.get("grounding") or {
                                  "checked": stats.get("requirements", 0) + stats.get("rejected", 0),
                                  "ungrounded": stats.get("rejected", 0)}),
                              "cross_check_added": stats.get("cross_check_added", 0),
                              "note": "checked live inside record_requirement; rejected quotes were sent back to the agent"})
    else:
        bad = stats.get("ungrounded", 0)
        _emit(config)("ground", status="warn" if bad else "ok",
                      detail={"checked": stats.get("returned", 0), "ungrounded": bad, "invalid": stats.get("invalid", 0)})
    return {"requirements": [normalize_carrier_requirement(r) for r in state["requirements"]]}



def _insights(config: RunnableConfig, state: dict, phase: str) -> dict | None:
    """Build and send the insight cards (generative UI). Kept on live_eval so a reload shows them.
    Never fails the run."""
    emit = _emit(config)
    if _legacy(config):
        return None
    try:
        from .insights import build
        cards = build(state["requirements"], state["findings"], state["policy"],
                      {k: v for k, v in (state.get("live_eval") or {}).items() if k != "insights"} or None,
                      state.get("report"), phase)
    except Exception as exc:  # noqa: BLE001 — cards are a view; the review result stands without them
        log.warning("insight cards failed: %s", exc)
        return None
    if hasattr(emit, "custom"):
        emit.custom("insights", cards)
    return cards


def _publish_findings(config: RunnableConfig, requirements: list[Requirement], findings: list[Finding]) -> None:
    from .compare import finding_payload
    patch = getattr(_emit(config), "patch", None)
    if patch:
        rows = [finding_payload(f.requirement_index, requirements[f.requirement_index], f) for f in findings]
        patch("/requirements", {row["id"]: row for row in rows})


def _compare(state: ReviewState, config: RunnableConfig) -> ReviewState:
    _start(config, "compare")
    t = time.perf_counter()
    human = {int(k): v for k, v in (state.get("human") or {}).items()}
    findings = compare(state["requirements"], state["policy"], human=human, flags=state.get("flags") or [])
    raw = [check(r, state["policy"])[0] for r in state["requirements"]]
    elapsed = (time.perf_counter() - t) * 1000
    _emit(config)("compare", detail={"rules_applied": len(findings),
                                      "met": raw.count("met"), "not_met": raw.count("not_met")},
                  duration_ms=elapsed)
    _publish_findings(config, state["requirements"], findings)
    return {"findings": findings}


def _crosscheck(state: ReviewState, config: RunnableConfig) -> ReviewState:
    if _legacy(config):
        return {}
    from .evaluator import identity

    _start(config, "crosscheck")
    evaluation = state.get("evaluator") or {"status": "unavailable", "reason": "No evaluator reading", "requirements": [], "stats": {}}
    main_stats = state.get("extract_stats") or {}
    label = evaluation.get("model")
    if label and identity(label) in {identity(m) for m in main_stats.get("models_used", [])}:
        evaluation = {**evaluation, "status": "unavailable", "reason": "Evaluator and main used the same model", "requirements": []}
        _emit(config)("evaluator", status="skipped", detail={"model": label, "reason": evaluation["reason"]})
    primary_rules = str(state.get("extractor", "")).startswith("rules")
    rules = state["requirements"] if primary_rules else extract_requirements(state["sections"])
    reqs, live, indexes = reconcile(state["requirements"], evaluation, rules, state["policy"], primary_rules=primary_rules)
    stats = evaluation.get("stats") or {}
    live["usage"] = {"main": {"tokens": main_stats.get("tokens"), "cost": main_stats.get("cost_usd")},
                     "evaluator": {"tokens": stats.get("tokens"), "cost": stats.get("cost_usd")}}
    live["tokens"] = sum(s.get("tokens") or 0 for s in (main_stats, stats))
    costs = [s.get("cost_usd") for s in (main_stats, stats) if s.get("steps")]
    live["cost"] = sum(costs) if all(c is not None for c in costs) else None
    flags = remap_flags(state.get("flags") or [], indexes)
    findings = compare(reqs, state["policy"], flags=flags, shadow=shadow_index(live))
    emit = _emit(config)
    emit("crosscheck", status="warn" if any(live["counts"][k] for k in ("miss", "extra", "conflict")) else
         "ok" if live["status"] == "available" else "skipped",
         detail={"counts": live["counts"], "reason": live["reason"], "agreement_rate": live["agreement_rate"]})
    _publish_findings(config, reqs, findings)
    if hasattr(emit, "custom"):
        emit.custom("live_eval", live)
    live["insights"] = _insights(config, {**state, "requirements": reqs, "findings": findings, "live_eval": live}, "draft")
    return {"requirements": reqs, "findings": findings, "flags": flags, "live_eval": live, "evaluator": evaluation}


def _gate(state: ReviewState, config: RunnableConfig, findings) -> None:
    raw = [check(r, state["policy"])[0] for r in state["requirements"]]
    downgraded = sum(1 for r, f in zip(raw, findings) if r != f.status)
    _start(config, "gate")
    _emit(config)("gate", status="warn" if downgraded else "ok",
                  detail={"threshold": CONFIDENCE_THRESHOLD, "sent_to_human": downgraded})


def _session(config) -> str | None:
    rid = getattr(_emit(config), "thread_id", None)
    return f"review-{rid}" if rid else None


def _audit(state: ReviewState, config: RunnableConfig) -> ReviewState:
    """Model audit of the extraction: obligations with no finding go to the reviewer (R1.audit)."""
    from .checks import audit
    _start(config, "audit")
    t = time.perf_counter()
    cfg = config.get("configurable") or {}
    added, stats = audit(state["sections"], state["policy"], state["requirements"], cfg, _session(config))
    if not _legacy(config):
        added = new_audit_items(state["requirements"], added)
        if stats.get("ok"):
            stats["added"] = len(added)
    _emit(config)("audit", status="skipped" if not stats.get("ok") and stats.get("skipped") else
                  "warn" if added or not stats.get("ok") else "ok",
                  detail=stats, duration_ms=(time.perf_counter() - t) * 1000)
    if not added:
        _gate(state, config, state["findings"])
        return {"audit": stats}
    reqs = state["requirements"] + added
    human = {int(k): v for k, v in (state.get("human") or {}).items()}
    findings = compare(reqs, state["policy"], human=human, flags=state.get("flags") or [], shadow=shadow_index(state.get("live_eval")))
    _publish_findings(config, reqs, findings)
    _gate({**state, "requirements": reqs}, config, findings)
    return {"audit": stats, "requirements": reqs, "findings": findings}


def _verify(state: ReviewState, config: RunnableConfig) -> ReviewState:
    """After the reviewer answered: a model re-reads each answer against the data. Concerns send the
    run back to the reviewer once (only those items); the reviewer's answer then stands."""
    from .checks import verify
    cfg = config.get("configurable") or {}
    if state.get("verified") or not state.get("human") or not cfg.get("human_review"):
        return {}
    _start(config, "verify")
    t = time.perf_counter()
    concerns, stats = verify(state["requirements"], state["policy"], state["human"], cfg, describe, _session(config))
    _emit(config)("verify", status="skipped" if stats.get("skipped") else "warn" if concerns or not stats.get("ok") else "ok",
                  detail={**{k: v for k, v in stats.items() if k != "raw"}, "items": [c["index"] for c in concerns]},
                  duration_ms=(time.perf_counter() - t) * 1000)
    return {"verified": True, "concerns": concerns}


def _after_verify(state: ReviewState) -> str:
    return "review" if state.get("concerns") and not state.get("reverified") else "summarize"


def review_items(state: ReviewState) -> list[dict]:
    """What a reviewer is asked to settle: findings that need a human and that a person can decide."""
    from .decisions import Decision
    items = []
    shadow = shadow_index(state.get("live_eval"))
    for f in state["findings"]:
        if not Decision(f.status, f.reason, f.rule).asks_human:
            continue
        r = state["requirements"][f.requirement_index]
        source = ("audit model" if r.origin == "audit" else "rules cross-check" if r.origin == "cross_check" else
                  "rules extractor" if str(state.get("extractor", "")).startswith("rules") else "agent")
        items.append({"index": f.requirement_index, "line": r.line, "kind": r.kind, "value": r.value,
                      "anchor": r.source_anchor, "quote": r.source_text, "rule": f.rule, "reason": f.reason,
                      "source": "cross-check" if f.rule in ("R1.shadow", "R1.conflict", "R1.extra") else source,
                      "readings": shadow.get(f.requirement_index)})
    return items


def _adjudicated(state: ReviewState, human: dict) -> list[Requirement]:
    requirements = list(state["requirements"])
    shadows = shadow_index(state.get("live_eval"))
    for i, answer in human.items():
        idx = int(i)
        chosen = answer.get("reading")
        reading = shadows.get(idx, {}).get(chosen) if chosen else None
        if reading:
            requirements[idx] = requirements[idx].model_copy(update={
                "line": reading["line"], "kind": reading["kind"], "value": reading["value"],
                "source_anchor": reading["anchor"], "source_text": reading["quote"]})
    return requirements


def _answer(a: dict) -> dict:
    answer = {"decision": a["decision"], "note": a.get("note", "")}
    if a.get("reading") in ("main", "evaluator", "rules"):
        answer["reading"] = a["reading"]
    return answer


def _review_again(state: ReviewState, config: RunnableConfig) -> ReviewState:
    """Second (last) round: only the answers the verify model questioned, with its reason."""
    _start(config, "review")
    byi = {i["index"]: i for i in review_items({**state, "findings": compare(
        state["requirements"], state["policy"], flags=state.get("flags") or [], shadow=shadow_index(state.get("live_eval")))})}
    items = []
    for c in state["concerns"]:
        r = state["requirements"][c["index"]]
        base = byi.get(c["index"]) or {"index": c["index"], "line": r.line, "kind": r.kind, "value": r.value,
                                       "anchor": r.source_anchor, "quote": r.source_text, "rule": "R0.human", "reason": ""}
        items.append({**base, "round": 2, "previous": c["previous"], "suggested": c["suggested"], "concern": c["reason"]})
    answers = interrupt({"items": items, "flags": [], "round": 2})
    human = dict(state["human"])
    item_ids = {it["index"] for it in items}
    answered = {
        str(a["index"]): _answer(a)
        for a in answers
        if a.get("index") in item_ids and a.get("decision") in ("met", "not_met", "needs_human", "not_a_requirement")
    }
    for i, answer in answered.items():
        if "reading" not in answer and human.get(i, {}).get("reading"):
            answer["reading"] = human[i]["reading"]
    human.update(answered)
    requirements = _adjudicated(state, human)
    findings = compare(requirements, state["policy"], human={int(k): v for k, v in human.items()},
                       flags=state.get("flags") or [], shadow=shadow_index(state.get("live_eval")))
    changed = sum(1 for c in state["concerns"] if human.get(str(c["index"]), {}).get("decision") != c["previous"])
    _emit(config)("review", detail={"round": 2, "items": len(items), "answered": len(answered), "changed": changed})
    _publish_findings(config, requirements, findings)
    return {"human": human, "findings": findings, "requirements": requirements, "reverified": True}


def _review(state: ReviewState, config: RunnableConfig) -> ReviewState:
    cfg = config.get("configurable") or {}
    if state.get("concerns") and not state.get("reverified") and cfg.get("human_review"):
        return _review_again(state, config)
    items = review_items(state)
    if not items or not cfg.get("human_review") or state.get("human"):
        _emit(config)("review", status="skipped", detail={"reason": "nothing for a reviewer" if not items else
                                                          "already reviewed" if state.get("human") else "human review off",
                                                          "items": len(items)})
        return {}
    _start(config, "review")
    answers = interrupt({"items": items, "flags": state.get("flags") or []})     # ← the run pauses here
    human = {str(a["index"]): _answer(a) for a in answers
             if a.get("decision") in ("met", "not_met", "needs_human", "not_a_requirement")}
    requirements = _adjudicated(state, human)
    findings = compare(requirements, state["policy"], human={int(k): v for k, v in human.items()},
                       flags=state.get("flags") or [], shadow=shadow_index(state.get("live_eval")))
    _emit(config)("review", detail={"items": len(items), "answered": len(human),
                                    "decisions": {d: sum(1 for v in human.values() if v["decision"] == d) for d in
                                                  ("met", "not_met", "needs_human", "not_a_requirement")}})
    _publish_findings(config, requirements, findings)
    return {"human": human, "findings": findings, "requirements": requirements}


def _summarize(state: ReviewState, config: RunnableConfig) -> ReviewState:
    _start(config, "summarize")
    counts = {"met": 0, "not_met": 0, "needs_human": 0}
    for f in state["findings"]:
        if f.status == "dismissed":                 # not counted as met: it isn't a requirement at all
            counts["dismissed"] = counts.get("dismissed", 0) + 1
        else:
            counts[f.status] += 1
    counts["total"] = len(state["findings"]) - counts.get("dismissed", 0)
    flags = state.get("flags") or []
    if flags:
        counts["flags"] = flags
    from .decisions import Decision
    decisions = [Decision(f.status, f.reason, f.rule) for f in state["findings"]]
    unresolved_flags = [] if state.get("human") else flags        # a reviewer has seen the flags
    unchecked = ("LLM fallback" in str(state.get("extractor", "")) and not (state.get("audit") or {}).get("ok")
                 and (state.get("live_eval") or {}).get("status") != "available")
    status, note = decide_review(decisions, len(state["requirements"]), unresolved_flags, unchecked)
    if note:
        counts["note"] = note
    if state.get("human"):
        counts["reviewed_by_human"] = len(state["human"])
    es = state.get("extract_stats") or {}
    if "cost_usd" in es:
        counts["cost_usd"] = es["cost_usd"]
    if es.get("tokens"):
        counts["tokens"] = es["tokens"]
    _emit(config)("summarize", detail={**counts, "status": status})
    return {"summary": counts, "status": status}


_LINES = {"general_liability": "General Liability", "tech_eo": "Tech E&O", "cyber": "Cyber", "dno": "D&O", "epl": "EPL",
          "auto": "Auto", "workers_comp": "Workers' Comp", "umbrella": "Umbrella"}


def describe(r: Requirement) -> str:
    v, line = r.value or {}, _LINES.get(r.line, r.line)
    if r.kind == "coverage_limit":
        return f"{line} {'at least ' if v.get('floor') else ''}${v.get('amount', 0):,.0f} {str(v.get('basis', '')).replace('_', ' ')}"
    if r.kind == "carrier_rating":
        return f"A.M. Best {v.get('min_rating')}{' ' + v['min_size'] if v.get('min_size') else ''} or better"
    if r.kind == "admitted_carrier":
        return "No risk retention groups" if v.get("no_rrg") else f"Admitted carrier{' in ' + v['state'] if v.get('state') else ''}"
    if r.kind == "notice_of_cancellation":
        return f"{v.get('days')} days' notice of cancellation"
    if r.kind == "other":
        return v.get("description") or "Other requirement"
    return f"{r.kind.replace('_', ' ').capitalize()} ({line})"


def _report(state: ReviewState, config: RunnableConfig) -> ReviewState:
    """Plain-language outcome. Runs after the decisions (and after a reviewer's answers); changes no verdict."""
    from .report import write_report
    _start(config, "report")
    t = time.perf_counter()
    order = {"not_met": 0, "needs_human": 1, "met": 2, "dismissed": 3}
    rows = sorted(({"status": f.status, "rule": f.rule, "reason": f.reason, "what": describe(r),
                    "anchor": r.source_anchor, "quote": r.source_text}
                   for f, r in ((f, state["requirements"][f.requirement_index]) for f in state["findings"])),
                  key=lambda x: order.get(x["status"], 9))
    emit = _emit(config)
    rid = getattr(emit, "thread_id", None)
    rep = write_report(rows, state.get("summary") or {}, config.get("configurable") or {},
                       session=f"review-{rid}" if rid else None)
    emit("report", detail={"source": rep["source"], "gaps": len(rep["gaps"]), "open": len(rep["open"])},
         duration_ms=(time.perf_counter() - t) * 1000)
    if _legacy(config) and hasattr(emit, "custom"):
        emit.custom("report", rep)
    return {"report": rep, "report_rows": rows}


def _judge(state: ReviewState, config: RunnableConfig) -> ReviewState:
    if _legacy(config):
        return {}
    from .judge import judge

    _start(config, "judge")
    emit, cfg = _emit(config), config.get("configurable") or {}
    report, faithfulness, health = judge(state, cfg, _session(config))
    live = {**(state.get("live_eval") or {}), "report_faithfulness": faithfulness, "run_health": health}
    emit("judge", status="warn" if faithfulness["replaced"] else "ok",
         detail={"replaced": faithfulness["replaced"], "clarity": faithfulness["clarity"], "health": health["score"]})
    if hasattr(emit, "custom"):
        emit.custom("report", report)
        emit.custom("live_eval", live)
    live["insights"] = _insights(config, {**state, "report": report, "live_eval": live}, "final")
    return {"report": report, "live_eval": live}


def build_graph(checkpointer=None):
    g = StateGraph(ReviewState)
    for name, fn in [("parse", _parse), ("extract", _extract), ("ground", _ground),
                     ("evaluator", _evaluator), ("compare", _compare), ("crosscheck", _crosscheck), ("audit", _audit), ("review", _review), ("verify", _verify),
                     ("summarize", _summarize), ("report", _report), ("judge", _judge)]:
        g.add_node(name, fn)
    g.set_entry_point("parse")
    g.add_edge("parse", "extract")
    g.add_edge("parse", "evaluator")
    g.add_edge("extract", "ground")
    g.add_edge(["ground", "evaluator"], "compare")
    g.add_edge("compare", "crosscheck")
    g.add_edge("crosscheck", "audit")
    g.add_edge("audit", "review")
    g.add_edge("review", "verify")
    g.add_conditional_edges("verify", _after_verify, {"review": "review", "summarize": "summarize"})
    g.add_edge("summarize", "report")
    g.add_edge("report", "judge")
    g.add_edge("judge", END)
    return g.compile(checkpointer=checkpointer)


GRAPH = build_graph()


def run_review(contract_text: str, policy: dict | list[dict], emit: Emit | None = None, llm_factory=None,
               agent_model_factory=None, fallback_factory=None, *, checkpointer=None, thread_id: str | None = None,
               resume: list | None = None, human_review: bool | None = None, hooks: dict | None = None) -> ReviewState:
    """Without a checkpointer: one straight run (tests, scripts).
    With one: durable. A thread that already has a checkpoint continues from it (crash resume);
    `resume` answers a paused human review. The result has `interrupt` when the run paused.
    hooks (all optional): should_cancel, recorder, progress, breaker (see agent.harness.run_agent_async)."""
    if human_review is None:
        human_review = os.environ.get("HUMAN_REVIEW", "on").lower() not in ("off", "0", "false")
    from .evaluator import identity, model_identity

    main_provider = configured_provider()
    configured_main = model_identity(main_provider, os.environ.get("LLM_MODEL")) if main_provider else None
    configurable = {"emit": emit or _noop, "human_review": bool(checkpointer) and human_review,
                    "legacy_review": os.environ.get("REVIEW_LEGACY") == "on",
                    "main_model_identity": configured_main if not agent_model_factory and _extractor_choice() == "agent" else None}
    if fallback_factory:
        configurable["fallback_factory"] = fallback_factory
    if llm_factory:
        configurable["llm_factory"] = llm_factory
    if agent_model_factory:
        configurable["agent_model_factory"] = agent_model_factory
    configurable.update({k: v for k, v in (hooks or {}).items() if v is not None})
    if configurable.get("main_label"):
        configurable["main_model_identity"] = identity(configurable["main_label"])
    if checkpointer is None:
        return GRAPH.invoke({"contract_text": contract_text, "policy": parse_policy(policy)},
                            config={"configurable": configurable})
    graph = build_graph(checkpointer)
    config = {"configurable": {**configurable, "thread_id": thread_id}}
    if resume is not None:
        out = graph.invoke(Command(resume=resume), config)
    elif graph.get_state(config).next:                              # an earlier attempt stopped mid-way
        out = graph.invoke(None, config)
    else:
        out = graph.invoke({"contract_text": contract_text, "policy": parse_policy(policy)}, config)
    if out.get("__interrupt__"):
        out["interrupt"] = out["__interrupt__"][0].value
    return out


def make_serializer():
    """Checkpoint serializer that explicitly allows the engine's own Pydantic types."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    allowed = [("reviewer.schemas", n) for n in ("Requirement", "Policy", "Section", "Finding", "Coverage", "Carrier")]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)
