"""Agent harness: a LangChain `create_agent` graph wrapped in middleware, streamed as AG-UI.

    create_agent(model, tools, middleware=[
        HarnessMiddleware        rate-limit retries (visible), pacing, budget warning,
                                 loop detection, tool errors → messages the agent can act on
        ModelCallLimitMiddleware hard cap on model calls (built in)
        ToolCallLimitMiddleware  hard cap on tool calls (built in)
    ])
    → ag_ui_langgraph.LangGraphAgent.run()  → AG-UI events (TEXT_MESSAGE_*, REASONING_*,
                                              TOOL_CALL_*, STEP_*, CUSTOM harness.*)
    → AguiSink.forward()                     → worker → Postgres NOTIFY → API → SSE → browser

After the run, a coverage cross-check compares the agent's requirements with the rules
extractor; anything the agent missed is added for a human (origin = cross_check).
The agent gathers evidence only; met / not met is recomputed by code afterwards.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from typing import Any

from ag_ui.core import EventType, RunAgentInput, UserMessage
from ag_ui_langgraph import LangGraphAgent
from langchain.agents import create_agent
from collections import Counter

from langchain.agents.middleware.types import ModelResponse, hook_config
from langchain_core.callbacks import AsyncCallbackHandler
from langchain.agents.middleware import (
    AgentMiddleware, ClearToolUsesEdit, ContextEditingMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware,
)
from langgraph.errors import GraphBubbleUp
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from ..cost import review_cost
from ..errors import Cancelled
from ..extract_rules import extract_requirements
from ..schemas import PolicyInput, Requirement, Section
from .tools import open_rejections, ToolContext, build_tools

log = logging.getLogger("reviewer.agent")
AGENT_VERSION = "agent-v7"

PLAN_NOTE = """

PLANNING STEP (no tools available in this call): list every insurance obligation you see, grouped
by section anchor, one short line each (line, kind, amount/basis or other detail). Include carrier
rules and anything conditional. Do not record anything yet; the next call records the whole plan
in ONE record_requirements call."""

SYSTEM = """You are an insurance requirements analyst working for an insurance carrier.
Your job: find EVERY insurance requirement in a client contract and record it with the tools.

The full contract is in the user's message.
1. Read it all, then record EVERY requirement in ONE call: record_requirements(items=[...]).
   One item per limit: "$1M per occurrence and $2M aggregate" is two items. Model calls are
   limited and slow, so never record requirements one call at a time.
2. Kinds and the fields they need (leave every other field out). Every item also has kind, quote
   (the contract's exact words) and anchor. "line" is the COVERAGE LINE, one of general_liability,
   umbrella, auto, workers_comp, tech_eo, cyber, dno, epl or any. It is never the clause text.
   - coverage_limit: line, amount (number), basis (per_occurrence | per_claim | aggregate).
     "the greater of $5M or 2x fees" is a coverage_limit of 5000000 (quote the "greater of" words:
     code treats it as a floor), plus flag_for_human with its id.
   - additional_insured, waiver_of_subrogation, primary_noncontributory: line
   - carrier_rating: line "any", min_rating as written (e.g. "A-" or "A- VII")
   - admitted_carrier: line "any", includes an insurer licensed in the state. Set state if the contract names one ("New York").
     A ban on risk retention groups is its own admitted_carrier item (quote the ban).
   - notice_of_cancellation: line "any", days (number)
   - other: any line, description: an insurance obligation none of the kinds above can express
     (a tail period after the contract ends). A person reviews every "other".
     Workers' comp "as required by statute" is kind other, line workers_comp: code checks it against the policy.
3. check_requirements answers met / not met / needs human about the POLICY. That is not an error:
   never resend or change an item because it is "not met". Fix only the items answered REJECTED: each REJECTED line names the item and usually gives the
   exact words to quote; resend that item with those words. ALREADY RECORDED items are done.
   For "Line: USD 2M each claim / USD 2M annual aggregate" quote each part separately
   ("USD 2M each claim", "USD 2M annual aggregate").
   Use list_recorded if you need the ids again.
4. You only record what the CONTRACT requires. You never see the policy and never judge it:
   code compares every requirement with the policy after you finish.
5. Use flag_for_human only for CONTRACT wording a person must interpret ("the greater of $5M or
   2x fees", a schedule you can't see), with the requirement_ids it concerns. Never flag a
   requirement just because a policy might not meet it. Never guess.
6. Call finish. The first finish returns a SELF-REVIEW checklist: compare it with the contract
   ONCE, record or flag anything missing, then call finish again. Keep the self-review short.

Before each batch of tool calls, write one or two plain sentences saying what you are about to
record and from which section. They are shown live to the human reviewer.

Lines: general_liability, tech_eo (also "professional liability"), cyber, dno, epl, auto,
workers_comp, umbrella (also "excess liability"). Amounts in dollars: "Two Million Dollars
($2,000,000)" = 2000000, "USD 2M" = 2000000."""


class Budget:
    def __init__(self):
        self.max_steps = int(os.environ.get("AGENT_MAX_STEPS", "20"))
        self.max_tool_calls = int(os.environ.get("AGENT_MAX_TOOL_CALLS", "80"))
        self.max_seconds = float(os.environ.get("AGENT_MAX_SECONDS", "420"))
        self.min_interval = float(os.environ.get("AGENT_MIN_INTERVAL", "0"))
        self.rate_limit_retries = int(os.environ.get("AGENT_RATE_LIMIT_RETRIES", "2"))
        self.model_timeout = float(os.environ.get("AGENT_MODEL_TIMEOUT", "120"))   # one model call, hard cap
        # Context trimming: once the conversation passes this many tokens, old tool results are
        # replaced by "[cleared]" (the contract itself is in the user message and is never cleared).
        self.context_trigger = int(os.environ.get("AGENT_CONTEXT_TRIGGER", "6000"))
        self.context_keep = int(os.environ.get("AGENT_CONTEXT_KEEP", "3"))
        self.self_review = os.environ.get("AGENT_SELF_REVIEW", "on").lower() not in ("off", "0", "false")
        self.plan = os.environ.get("AGENT_PLAN", "on").lower() not in ("off", "0", "false")


def rate_limit_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait if this is a rate-limit / overload error, else None."""
    text = f"{type(exc).__name__} {exc}"
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if not (status in (429, 503) or re.search(r"\b429\b|RESOURCE_EXHAUSTED|rate.?limit|quota|overloaded|UNAVAILABLE", text, re.I)):
        return None
    m = re.search(r"retry(?:[ _-]?delay|[ -]?after)?['\" :]*(?:in )?([0-9]+(?:\.[0-9]+)?)\s*s", text, re.I)
    hinted = float(m.group(1)) if m else 0
    return min(90.0, max(hinted + 1, 10 * 2 ** attempt))


NUDGE = ("Harness: you were repeating yourself. You have already worked out the items: stop re-checking and "
         "make the tool call now, in this reply (record_requirements with every item, or finish).")


class RepetitionError(RuntimeError):
    def __init__(self, line: str, times: int):
        super().__init__(f"model is repeating itself ({times}x): {line[:120]}")
        self.line, self.times = line, times


class RepetitionGuard(AsyncCallbackHandler):
    """Watches the streamed text and reasoning of each model call and stops the call when the same
    sentence keeps coming back (small reasoning models can loop until the timeout: seen with free
    Nemotron Nano, 120s of one repeated sentence)."""
    raise_error = True

    def __init__(self, window: int = 6000, min_len: int = 30, repeats: int = 6):
        self.window, self.min_len, self.repeats = window, min_len, repeats
        self.buf: dict[Any, str] = {}
        self.since: dict[Any, int] = {}

    @staticmethod
    def _text(token: str, chunk) -> str:
        out = token or ""
        msg = getattr(chunk, "message", None)
        if msg is not None:
            ak = getattr(msg, "additional_kwargs", None) or {}
            r = ak.get("reasoning_content") or ak.get("reasoning")
            out += r if isinstance(r, str) else ""
            if isinstance(msg.content, list):
                for b in msg.content:
                    if isinstance(b, dict) and b.get("type") in ("reasoning", "thinking"):
                        out += str(b.get("reasoning") or b.get("thinking") or b.get("text") or "")
        return out

    async def on_llm_new_token(self, token: str, *, chunk=None, run_id=None, **kwargs) -> None:
        text = self._text(token, chunk)
        if not text:
            return
        buf = (self.buf.get(run_id, "") + text)[-self.window:]
        self.buf[run_id] = buf
        self.since[run_id] = self.since.get(run_id, 0) + len(text)
        if self.since[run_id] < 400:
            return
        self.since[run_id] = 0
        parts = [p.strip() for p in re.split(r"\n+|(?<=[.!?])\s+", buf) if len(p.strip()) >= self.min_len]
        if parts:
            line, times = Counter(parts).most_common(1)[0]
            if times >= self.repeats:
                raise RepetitionError(line, times)

    async def on_llm_end(self, response, *, run_id=None, **kwargs) -> None:
        self.buf.pop(run_id, None)
        self.since.pop(run_id, None)


class FallbackMiddleware(AgentMiddleware):
    """Model fallback chain, e.g. free Nemotron → Gemini. Outermost model wrapper, so the harness's
    rate-limit retries run per model first; when a model is exhausted or fails, the next one takes
    the same request. Every switch is announced as a CUSTOM event."""

    def __init__(self, fallbacks: list[tuple[BaseChatModel, str]], primary_name: str,
                 ctx: ToolContext | None = None, breaker=None):
        super().__init__()
        self.fallbacks, self.primary_name = fallbacks, primary_name
        self.ctx, self.breaker = ctx, breaker
        self.active = primary_name          # sticky: once switched, later calls start on the fallback
        self.used: list[str] = []

    async def awrap_model_call(self, request, handler):
        chain = [(None, self.primary_name)] + list(self.fallbacks)
        start = next((i for i, (_, n) in enumerate(chain) if n == self.active), 0)
        last: Exception | None = None
        for i in range(start, len(chain)):
            model, name = chain[i]
            if self.breaker is not None and not self.breaker.allow(name):
                # this model failed again and again recently: skip it instead of waiting on it
                await adispatch_custom_event("harness.circuit_open", {"model": name, **self.breaker.state(name)})
                last = last or RuntimeError(f"circuit open for {name}")
                continue
            if self.ctx is not None:
                self.ctx.active_model = name
            try:
                resp = await handler(request if model is None else request.override(model=model))
                self.active = name
                if name not in self.used:
                    self.used.append(name)
                if self.breaker is not None:
                    self.breaker.success(name)
                return resp
            except (GraphBubbleUp, Cancelled):
                raise
            except Exception as exc:  # noqa: BLE001
                last = exc
                if self.breaker is not None and not isinstance(exc, RepetitionError):
                    self.breaker.failure(name, f"{type(exc).__name__}: {str(exc)[:200]}")
                if i + 1 < len(chain):
                    await adispatch_custom_event("harness.model_fallback", {
                        "from": name, "to": chain[i + 1][1], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                    log.warning("model %s failed (%s); falling back to %s", name, type(exc).__name__, chain[i + 1][1])
        raise last or RuntimeError("no model available")  # type: ignore[misc]


class HarnessMiddleware(AgentMiddleware):
    """The parts of the harness that live inside the agent loop."""

    def __init__(self, budget: Budget, ctx: ToolContext, should_cancel=None, recorder=None, progress=None):
        super().__init__()
        self.budget, self.ctx = budget, ctx
        self.should_cancel, self.recorder, self.progress = should_cancel, recorder, progress
        self.just_planned = False
        self.step = 0
        self.model_calls = 0
        self.repetition_retried = False
        self.last_call_at = 0.0
        self.calls: dict[str, int] = {}
        self.warned = False

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime) -> dict[str, Any] | None:
        if self.ctx.finished:                       # finish() succeeded: end without another model call
            return {"jump_to": "end"}
        if self.should_cancel and await asyncio.to_thread(self.should_cancel):
            self.ctx.cancelled = True
            await adispatch_custom_event("harness.cancelled", {"step": self.step})
            return {"jump_to": "end"}
        made = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        left = self.budget.max_steps - made
        if left <= 3 and not self.warned:
            self.warned = True
            await adispatch_custom_event("harness.budget_warning", {"model_calls_left": left})
            return {"messages": [HumanMessage(
                f"Harness: only {left} model calls left. Record anything still missing now, "
                "in one turn, then call finish.")]}
        return None

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime) -> dict[str, Any] | None:
        if self.just_planned:                       # the plan is written: now record it, with tools
            self.just_planned = False
            return {"messages": [HumanMessage("Plan noted. Now record every requirement in your plan in ONE "
                                              "record_requirements call.")], "jump_to": "model"}
        return None

    async def awrap_model_call(self, request, handler):
        planning = (self.budget.plan and not self.ctx.planned and not self.ctx.resumed_from
                    and not any(isinstance(m, AIMessage) for m in request.messages))
        if planning:
            request = request.override(tools=[], system_prompt=(request.system_prompt or "") + PLAN_NOTE)
        self.step += 1
        started = time.monotonic()
        response = await self._call_model(request, handler, planning)
        msgs = getattr(response, "result", None) or []
        if planning:
            self.ctx.planned = True
            ai = next((m for m in msgs if isinstance(m, AIMessage)), None)
            if ai is not None and not ai.tool_calls:
                self.ctx.plan = ai.text if hasattr(ai, "text") and isinstance(ai.text, str) else str(ai.content)
                self.just_planned = True
                await adispatch_custom_event("harness.plan", {"chars": len(self.ctx.plan)})
        self._account(msgs)
        self._record(request, msgs, planning, started)
        return response

    def _record(self, request, messages, planning, started, error=None):
        if self.recorder is None:
            return
        from langchain_core.messages import message_to_dict, messages_to_dict
        try:
            self.recorder({"step": self.step, "model": self.ctx.active_model,
                           "planning": planning, "ms": round((time.monotonic() - started) * 1000),
                           "request": {"system_prompt": request.system_prompt,
                                       "messages": messages_to_dict(request.messages),
                                       "tools": [getattr(t, "name", str(t)) for t in (request.tools or [])],
                                       **({"failure": type(error).__name__} if error else {})},
                           "response": [message_to_dict(m) for m in messages]})
        except Exception as exc:  # noqa: BLE001 — a recording must not fail the review
            log.warning("could not record model call: %s", exc)

    def _account(self, msgs) -> None:
        u = self.ctx.usage.setdefault(self.ctx.active_model or "model", {"input": 0, "output": 0, "reported_cost": None})
        for m in msgs:
            um = getattr(m, "usage_metadata", None) or {}
            i, o = int(um.get("input_tokens") or 0), int(um.get("output_tokens") or 0)
            u["input"] += i
            u["output"] += o
            self.ctx.tokens += int(um.get("total_tokens") or (i + o))
            meta = getattr(m, "response_metadata", None) or {}
            cost = meta.get("cost") or (meta.get("token_usage") or {}).get("cost") or (meta.get("usage") or {}).get("cost")
            if isinstance(cost, (int, float)):
                u["reported_cost"] = (u["reported_cost"] or 0) + float(cost)

    async def _call_model(self, request, handler, planning):
        if self.budget.min_interval and self.last_call_at:
            gap = self.budget.min_interval - (time.monotonic() - self.last_call_at)
            if gap > 0:
                await adispatch_custom_event("harness.pacing", {"sleep_s": round(gap, 1)})
                await asyncio.sleep(gap)
        attempt = 0
        while True:
            call_started = time.monotonic()
            self.model_calls += 1
            try:
                try:
                    response = await asyncio.wait_for(handler(request), timeout=self.budget.model_timeout)
                except asyncio.TimeoutError:
                    await adispatch_custom_event("harness.model_timeout", {"seconds": self.budget.model_timeout})
                    raise TimeoutError(f"model call took longer than {self.budget.model_timeout:.0f}s") from None
                self.last_call_at = time.monotonic()
                return response
            except GraphBubbleUp:
                raise
            except RepetitionError as exc:
                self._record(request, [], planning, call_started, exc)
                await adispatch_custom_event("harness.repetition", {"repeated": exc.line[:160], "times": exc.times,
                                                                    "during_self_review": self.ctx.self_reviewed})
                if self.ctx.self_reviewed and self.ctx.requirements:
                    # the checklist was already shown; a looping self-review adds nothing: keep what's recorded
                    self.ctx.finished = True
                    self.ctx.final_notes = self.ctx.final_notes or "Self-review cut short: the model started repeating itself."
                    return ModelResponse(result=[AIMessage(content="(stopped by the harness: the model was repeating "
                                                                   "itself during self-review; keeping what was recorded)")])
                if not self.repetition_retried:
                    # one more try on the same model, told to stop deliberating (the loop usually starts
                    # after the model has already worked out every item, as in the lease run)
                    self.repetition_retried = True
                    await adispatch_custom_event("harness.repetition_retry", {"step": self.step})
                    request = request.override(messages=[*request.messages, HumanMessage(NUDGE)])
                    continue
                raise                                       # next model in the fallback chain
            except Exception as exc:  # noqa: BLE001
                self._record(request, [], planning, call_started, exc)
                wait = rate_limit_wait(exc, attempt)
                if wait is None or attempt >= self.budget.rate_limit_retries:
                    raise
                attempt += 1
                await adispatch_custom_event("harness.rate_limited", {
                    "retry_in_s": round(wait), "attempt": attempt, "max_attempts": self.budget.rate_limit_retries,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                log.warning("rate limited; retrying in %.0fs (%d/%d)", wait, attempt, self.budget.rate_limit_retries)
                await asyncio.sleep(wait)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        key = f"{call['name']}:{sorted((call.get('args') or {}).items(), key=str)}"
        self.calls[key] = self.calls.get(key, 0) + 1
        if self.calls[key] >= 3:
            msg = ("HARNESS: you already made this exact call twice. Use the earlier result "
                   "and record something else, or call finish.")
            await adispatch_custom_event("harness.loop_blocked", {"tool": call["name"], "args": call.get("args")})
            return await self._short_circuit(call, msg)
        try:
            result = await handler(request)
            if self.progress is not None:            # crash resume: what's recorded survives this attempt
                try:
                    await asyncio.to_thread(self.progress.save, progress_snapshot(self.ctx))
                except Exception as e:  # noqa: BLE001
                    log.warning("could not save agent progress: %s", e)
            return result
        except GraphBubbleUp:
            raise                       # interrupts (human review) must reach LangGraph untouched
        except Exception as exc:  # noqa: BLE001 — a tool error becomes a message, never a crash
            msg = f"ERROR: {type(exc).__name__}: {str(exc)[:300]}"
            await adispatch_custom_event("harness.tool_error", {"tool": call["name"], "error": msg})
            return await self._short_circuit(call, msg)

    @staticmethod
    async def _short_circuit(call: dict, content: str) -> ToolMessage:
        """The tool never ran, so the adapter sends no TOOL_CALL_RESULT; announce it ourselves
        (the sink turns this into a standard TOOL_CALL_RESULT for the same toolCallId)."""
        await adispatch_custom_event("harness.tool_result", {"tool_call_id": call["id"], "content": content})
        return ToolMessage(tool_call_id=call["id"], name=call["name"], status="error", content=content)


def _contract_message(sections: list[Section], independent: bool = False) -> str:
    body = "\n\n".join(f"[{s.anchor}]\n{s.text}" for s in sections)
    if independent:
        return f"Read these {len(sections)} contract sections and record their insurance obligations.\n\n{body}"
    return (f"Review this contract ({len(sections)} sections). The customer's policy is loaded; "
            f"use check_requirements to compare.\n\n{body}")


def cross_check(sections: list[Section], found: list[Requirement], flags: list[dict] | None = None) -> list[Requirement]:
    """Requirements the rules extractor finds that the agent did not record. Not added again:
    anything in a section the agent recorded as 'other' or flagged (it already went to a person).
    (Same amount at the same section is NOT enough: "USD 2M each claim / USD 2M annual aggregate" are two.)"""
    from ..carrier_rules import normalize_carrier_requirement
    found = [normalize_carrier_requirement(r) for r in found]
    have = {(r.line, r.kind, r.value.get("basis"), r.value.get("amount")) for r in found}
    have_kind = {(r.line, r.kind) for r in found}
    # a flag that names recorded ids means the agent recorded that section; a flag without ids may be
    # all there is for it (e.g. "12.2 is conditional"), so the rules still add what they find there
    handled = {r.source_anchor for r in found if r.kind == "other"} | {
        f.get("anchor") for f in (flags or []) if f.get("requirement_ids")}
    missed = []
    for r in extract_requirements(sections):
        key = (r.line, r.kind, r.value.get("basis"), r.value.get("amount"))
        if r.source_anchor in handled:
            continue
        if r.kind == "coverage_limit" and key in have:
            continue
        if r.kind != "coverage_limit" and ((r.line, r.kind) in have_kind or
                                           ((r.line == "any" or "any" in {l for l, k in have_kind if k == r.kind})
                                            and r.kind in {k for _, k in have_kind})):
            continue                    # the same endorsement / carrier rule, recorded on "any" or on a line
        missed.append(r.model_copy(update={"origin": "cross_check", "confidence": min(r.confidence, 0.5)}))
    return missed


def _recorded_list(ctx: ToolContext) -> str:
    from .tools import _short_req
    return "; ".join(_short_req(i, r) for i, r in enumerate(ctx.requirements))


def progress_snapshot(ctx: ToolContext) -> dict:
    """What a retried attempt needs to carry on instead of starting over."""
    return {"requirements": [r.model_dump() for r in ctx.requirements], "flags": ctx.flags,
            "rejected": len(ctx.rejected), "self_reviewed": ctx.self_reviewed, "plan": ctx.plan,
            "tokens": ctx.tokens, "usage": ctx.usage}


def _seed(ctx: ToolContext, saved: dict) -> None:
    ctx.requirements = [Requirement.model_validate(r) for r in saved.get("requirements") or []]
    ctx.flags = list(saved.get("flags") or [])
    ctx.self_reviewed = bool(saved.get("self_reviewed"))
    ctx.plan, ctx.planned = saved.get("plan") or "", True
    ctx.tokens, ctx.usage = int(saved.get("tokens") or 0), dict(saved.get("usage") or {})
    ctx.resumed_from = len(ctx.requirements)


async def run_agent_async(model: BaseChatModel, model_name: str, sections: list[Section], policy: PolicyInput | None,
                          sink, budget: Budget | None = None,
                          fallbacks: list[tuple[BaseChatModel, str]] | None = None, *,
                          should_cancel=None, recorder=None, progress=None, breaker=None, system_prompt: str = SYSTEM,
                          rules_crosscheck: bool = True, correct_basis: bool | None = None,
                          structured: bool = False) -> dict:
    """should_cancel() -> bool, recorder(call: dict), progress.load()/save(dict), breaker.allow/success/failure:
    all optional; the worker passes Postgres-backed ones."""
    budget = budget or Budget()
    if correct_basis is None:
        correct_basis = os.environ.get("REVIEW_LEGACY") != "on"
    publish = getattr(sink, "patch", None) if structured and policy is not None else None
    ctx = ToolContext(sections=sections, policy=policy, self_review=budget.self_review, correct_basis=correct_basis,
                      structured=structured, publish=publish)
    if structured and policy is not None:
        system_prompt += ("\nAfter recording, you may call check_requirements with the exact IDs returned. "
                          "A policy gap never changes what the contract requires. Keep every grounded obligation.")
    fallback_mw = FallbackMiddleware(fallbacks or [], model_name, ctx=ctx, breaker=breaker)
    saved = progress.load() if progress is not None else None
    if saved and saved.get("requirements"):
        _seed(ctx, saved)
        if publish:
            from ..compare import finding_payload
            for i, req in enumerate(ctx.requirements):
                row = finding_payload(i, req)
                publish(f"/requirements/{row['id']}", row)
        sink.custom("harness.resumed", {"requirements": ctx.resumed_from, "flags": len(ctx.flags),
                                        "self_reviewed": ctx.self_reviewed})
    guard = RepetitionGuard()
    for m in [model] + [f[0] for f in (fallbacks or [])]:
        try:
            m.callbacks = [*(m.callbacks or []), guard]
        except Exception:  # noqa: BLE001 — a model that can't take callbacks just runs unguarded
            log.debug("could not attach repetition guard to %s", type(m).__name__)
    ctx.sections_read.update(s.anchor for s in sections)       # the agent gets every section up front
    harness = HarnessMiddleware(budget, ctx, should_cancel=should_cancel, recorder=recorder, progress=progress)
    graph = create_agent(
        model, build_tools(ctx), system_prompt=system_prompt, checkpointer=InMemorySaver(), name="review_agent",
        middleware=[fallback_mw,                       # outermost: switches model when one is exhausted
                    harness,
                    ContextEditingMiddleware(edits=[ClearToolUsesEdit(
                        trigger=budget.context_trigger, keep=budget.context_keep,
                        exclude_tools=("list_recorded",), placeholder="[cleared: call list_recorded for the ids]")]),
                    ModelCallLimitMiddleware(run_limit=budget.max_steps, exit_behavior="end"),
                    ToolCallLimitMiddleware(run_limit=budget.max_tool_calls, exit_behavior="end")],
    )
    agent = LangGraphAgent(name="review_agent", graph=graph, emit_raw_events=False,
                           config={"recursion_limit": budget.max_steps * 4 + 20})
    run_input = RunAgentInput(thread_id=str(uuid.uuid4()), run_id=str(uuid.uuid4()), state={}, tools=[],
                              context=[], forwarded_props={},
                              messages=[UserMessage(id="contract", role="user", content=_contract_message(sections, independent=policy is None) + (
                                  "\n\nRESUMING after a crash. Already recorded (ids kept; do NOT record them again): "
                                  + _recorded_list(ctx) + ". Record anything still missing, then call finish."
                                  if ctx.resumed_from else ""))])
    stats: dict[str, Any] = {"steps": 0, "tool_calls": 0, "tokens": 0, "error": None, "repetition_stops": 0, "fallbacks": 0}
    started = time.monotonic()

    async def consume():
        async for ev in agent.run(run_input):
            if ev.type == EventType.STEP_STARTED and ev.step_name == "model":
                stats["steps"] += 1
            elif ev.type == EventType.TOOL_CALL_START:
                stats["tool_calls"] += 1
            elif ev.type == EventType.RUN_FINISHED:
                for u in (getattr(ev, "usage", None) or []):
                    u = u if isinstance(u, dict) else u.model_dump(by_alias=True)
                    stats["tokens"] += int(u.get("inputTokens") or 0) + int(u.get("outputTokens") or 0)
            elif ev.type == EventType.CUSTOM:
                stats["repetition_stops"] += int(ev.name == "harness.repetition")
                stats["fallbacks"] += int(ev.name == "harness.model_fallback")
                if ev.name == "harness.model_fallback" and isinstance(ev.value, dict):
                    stats.setdefault("fallback_errors", []).append(
                        {"model": ev.value.get("from"), "error": ev.value.get("error")})
            elif ev.type == EventType.RUN_ERROR:
                stats["error"] = ev.message
            sink.forward(ev)

    timed_out = False
    try:
        await asyncio.wait_for(consume(), timeout=budget.max_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        sink.custom("harness.time_budget", {"seconds": budget.max_seconds})
    finally:
        getattr(sink, "flush", lambda: None)()

    if ctx.cancelled:
        raise Cancelled("cancelled by user during the agent run")
    if stats["error"] and not ctx.requirements:
        raise RuntimeError(f"agent run failed: {stats['error']}")
    stop = ("finished" if ctx.finished else f"time budget ({budget.max_seconds:.0f}s)" if timed_out
            else f"step budget ({budget.max_steps})" if stats["steps"] >= budget.max_steps
            else "error: " + stats["error"] if stats["error"] else "ended without finish")

    missed = cross_check(sections, ctx.requirements, ctx.flags) if rules_crosscheck else []
    if rules_crosscheck:
        sink.custom("harness.cross_check", {
            "agent_found": len(ctx.requirements), "missed_by_agent": len(missed),
            "missed": [f"{m.line} {m.kind} {m.value}" for m in missed]})
    for correction in ctx.basis_corrections:
        sink.custom("harness.basis_corrected", correction)

    stats["tokens"] = max(stats["tokens"], ctx.tokens)     # the run's usage event is lost when it ends on an error
    cost, cost_by_model = review_cost(ctx.usage)
    summary = {"agent": AGENT_VERSION, "model": model_name, "models_used": fallback_mw.used or [model_name],
               "stop_reason": stop, **{k: stats[k] for k in ("steps", "tool_calls", "tokens", "repetition_stops", "fallbacks")},
               "requirements": len(ctx.requirements), "rejected": len(ctx.rejected), "cross_check_added": len(missed),
               "model_calls": harness.model_calls,
               "grounding": ctx.grounding if publish else None,
               "flags": ctx.flags, "notes": ctx.final_notes, "seconds": round(time.monotonic() - started, 1),
               "report": ctx.final_report, "plan": ctx.plan[:4000], "cost_usd": cost, "cost_by_model": cost_by_model,
               "usage": ctx.usage, "resumed_from": ctx.resumed_from, "unfixed_rejections": len(open_rejections(ctx)),
               "fallback_errors": stats.get("fallback_errors", [])}
    sink.custom("agent.summary", summary)
    return {"requirements": ctx.requirements + missed, "stats": summary}


def run_agent(*args, **kwargs) -> dict:
    """Sync entry point for the (sync) pipeline node.

    Runs in a fresh thread with its own event loop: otherwise the agent inherits the outer
    pipeline graph's run context and LangGraph treats it as a subgraph without a checkpointer."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-agent") as ex:
        return ex.submit(lambda: asyncio.run(run_agent_async(*args, **kwargs))).result()
