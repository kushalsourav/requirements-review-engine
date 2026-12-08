"""An independent second reading of the contract using the standard agent harness."""
from __future__ import annotations

import os

from .agui import AguiSink
from .agent.harness import Budget, run_agent
from .agent.models import get_chat_model
from .errors import Cancelled
from .llm import DEFAULT_MODELS
from .schemas import Section

SYSTEM = """Read the supplied text as contract evidence. Identify each insurance obligation a
counterparty could ask to verify. Record every discrete obligation with the shortest exact wording
that proves it and the supplied section anchor. Keep different lines, aggregate limits, endorsements,
carrier qualifications, and notice terms as separate items. A minimum based on a formula or a
statutory obligation still needs evidence. Record an untyped obligation as other when no type fits.
Use the recording tools, repair any rejected quote, then call finish. Report extraction only."""


# Default second reader: a free OpenRouter model from a different vendor than the main Nemotron
# (listed with native function calling). Gemini direct timed out in real runs (ReadTimeout), so the
# evaluator now stays on OpenRouter unless EVAL_PROVIDER says otherwise.
EVAL_DEFAULT = ("openrouter", "google/gemma-4-26b-a4b-it:free")
EVAL_FALLBACKS_DEFAULT = "openrouter:nvidia/nemotron-3.5-super-vl:free"


def model_identity(provider: str, model: str | None) -> str:
    name = (model or DEFAULT_MODELS.get(provider) or "").strip().lower()
    # The free and paid routes for the same OpenRouter model are one reader.
    if provider == "openrouter":
        name = name.removesuffix(":free")
        vendor, sep, model_id = name.partition("/")
        known = {"google": "gemini", "openai": "openai", "anthropic": "anthropic"}
        if sep and vendor in known:
            provider, name = known[vendor], model_id
    if provider == "gemini":
        name = name.removeprefix("models/")
    return f"{provider.lower()}:{name}"


def identity(label: str) -> str:
    provider, sep, model = label.partition(":")
    return model_identity(provider, model) if sep else label.strip().lower()


def selected_model(cfg: dict) -> tuple[str, str | None] | None:
    provider = cfg.get("evaluator_provider") or os.environ.get("EVAL_PROVIDER")
    model = cfg.get("evaluator_model") or os.environ.get("EVAL_MODEL")
    if provider:
        return provider.lower(), model
    if model:
        chosen, sep, name = model.partition(":")
        default = "gemini" if "/" not in model and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) else "openrouter"
        return (chosen, name) if sep and chosen in DEFAULT_MODELS else (default, model)
    if os.environ.get("OPENROUTER_API_KEY"):
        return EVAL_DEFAULT
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini", DEFAULT_MODELS["gemini"]
    first = next((item.strip() for item in os.environ.get("LLM_FALLBACKS", "").split(",") if item.strip()), None)
    if first:
        provider, _, model = first.partition(":")
        return provider.lower(), model or None
    return None


def enabled(cfg: dict) -> bool:
    explicit = cfg.get("evaluator_enabled")
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("EVALUATOR", "on").lower() not in ("off", "false", "0")


def reserved_model(cfg: dict) -> str | None:
    if not enabled(cfg):
        return None
    if cfg.get("evaluator_factory"):
        return identity(cfg["evaluator_label"]) if cfg.get("evaluator_label") else None
    selected = selected_model(cfg)
    return model_identity(*selected) if selected else None


def _fallbacks(primary_identity: str | None, chosen_identity: str, session: str) -> list:
    """EVAL_FALLBACKS (provider:model, comma separated); never the main model or the chosen one."""
    spec = os.environ.get("EVAL_FALLBACKS")
    if spec is None:
        spec = EVAL_FALLBACKS_DEFAULT if os.environ.get("OPENROUTER_API_KEY") else ""
    out = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        provider, _, name = item.partition(":")
        ident = model_identity(provider.lower(), name or None)
        if ident in (primary_identity, chosen_identity):
            continue
        try:
            out.append(get_chat_model(session_id=session, provider=provider.lower(), model=name or None))
        except Exception:  # noqa: BLE001 — a fallback that can't be built is skipped
            continue
    return out


def _reason(exc: Exception) -> str:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return f"{type(exc).__name__}: {str(exc)[:260]}" if status is None else f"{type(exc).__name__} ({status})"


def read(sections: list[Section], emit, cfg: dict) -> dict:
    label = None
    tried = {}
    if not enabled(cfg):
        return {"status": "unavailable", "reason": "EVALUATOR is off", "requirements": [], "stats": {}}
    source = emit.for_source("evaluator") if hasattr(emit, "for_source") else AguiSink(lambda event: None, source="evaluator")
    options = selected_model(cfg)
    if not options and not cfg.get("evaluator_factory"):
        return {"status": "unavailable", "reason": "No evaluator model is configured", "requirements": [], "stats": {}}
    try:
        assigned = reserved_model(cfg)
        primary = cfg.get("main_model_identity")
        if primary and assigned == primary:
            return {"status": "unavailable", "model": assigned, "reason": "Evaluator and main use the same model",
                    "requirements": [], "stats": {}}
        if cfg.get("evaluator_factory"):
            model, label = cfg["evaluator_factory"]()
        else:
            provider, name = options
            if provider == "scripted":
                raise ValueError("Scripted models are reserved for plumbing checks")
            label = f"{provider}:{name or DEFAULT_MODELS.get(provider) or ''}"
            model, label = get_chat_model(session_id=f"shadow-{source.thread_id}", provider=provider, model=name)
        if primary and identity(label) == primary:
            return {"status": "unavailable", "model": label, "reason": "Evaluator and main use the same model",
                    "requirements": [], "stats": {}}
        fallbacks = [] if cfg.get("evaluator_factory") else _fallbacks(primary, identity(label), f"shadow-{source.thread_id}")
        source.custom("evaluator.started", {"model": label, "fallbacks": [f[1] for f in fallbacks]})
        budget = Budget()
        budget.plan = budget.self_review = False
        result = run_agent(model, label, sections, None, source, budget=budget, fallbacks=fallbacks,
                           should_cancel=cfg.get("should_cancel"), recorder=cfg.get("evaluator_recorder"),
                           breaker=cfg.get("breaker"), system_prompt=SYSTEM, rules_crosscheck=False, structured=True, correct_basis=True)
        tried = result["stats"]
        label = (tried.get("models_used") or [label])[-1]         # the model that actually answered
        if tried["stop_reason"] != "finished":
            return {"status": "unavailable", "model": label, "reason": tried["stop_reason"],
                    "requirements": [], "stats": tried}
        return {"status": "available", "model": label, "requirements": result["requirements"], "stats": tried,
                "fallback_errors": tried.get("fallback_errors", [])}
    except Cancelled:
        raise
    except Exception as exc:  # evaluator availability must never stop a review
        return {"status": "unavailable", "model": label, "reason": _reason(exc), "requirements": [], "stats": tried}
