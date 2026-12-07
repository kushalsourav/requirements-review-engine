"""Dollars per review. OpenRouter publishes per-token prices on its models endpoint; they are
fetched once per process and cached. Free models cost $0. Unknown prices give cost None (shown as
"unknown"), never a guess. If a response reports its own cost, that number wins."""
from __future__ import annotations

import json
import logging
import os
import urllib.request

log = logging.getLogger("reviewer.cost")
_PRICES: dict[str, tuple[float, float]] | None = None


def _load_openrouter_prices() -> dict[str, tuple[float, float]]:
    global _PRICES
    if _PRICES is not None:
        return _PRICES
    _PRICES = {}
    if os.environ.get("OPENROUTER_PRICING", "on").lower() == "off":
        return _PRICES
    base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=5) as r:
            for m in json.loads(r.read()).get("data", []):
                p = m.get("pricing") or {}
                _PRICES[m["id"]] = (float(p.get("prompt") or 0), float(p.get("completion") or 0))
    except Exception as e:  # noqa: BLE001 — pricing is informational
        log.info("could not load OpenRouter prices (%s); cost will be unknown", e)
    return _PRICES


def price_per_token(model: str) -> tuple[float, float] | None:
    """(input, output) USD per token for a model label like 'openrouter:nvidia/x:free', or None."""
    provider, _, name = model.partition(":")
    if name.endswith(":free"):
        return 0.0, 0.0
    if provider == "openrouter":
        return _load_openrouter_prices().get(name)
    if model.startswith(("scripted", "replay")):
        return 0.0, 0.0
    env = os.environ.get(f"PRICE_{provider.upper()}")          # e.g. PRICE_GEMINI="0.0000003,0.0000025"
    if env:
        a, b = env.split(",")
        return float(a), float(b)
    return None


def review_cost(usage: dict[str, dict]) -> tuple[float | None, dict]:
    """usage: model -> {input, output, reported_cost}. Returns (total USD or None if any is unknown, per model)."""
    total, per, unknown = 0.0, {}, False
    for model, u in usage.items():
        if u.get("reported_cost") is not None:
            c = float(u["reported_cost"])
        elif (p := price_per_token(model)) is not None:
            c = u.get("input", 0) * p[0] + u.get("output", 0) * p[1]
        else:
            c, unknown = None, True
        per[model] = None if c is None else round(c, 6)
        total += c or 0
    return (None if unknown else round(total, 6)), per


def observe_call(calls: list[dict], stage: str, model: str, message) -> None:
    usage = getattr(message, "usage_metadata", None) or {}
    meta = getattr(message, "response_metadata", None) or {}
    cost = meta.get("cost")
    if cost is None:
        cost = (meta.get("token_usage") or meta.get("usage") or {}).get("cost")
    tokens = usage.get("total_tokens")
    price = price_per_token(model) if message is not None and cost is None else None
    if price == (0, 0):
        cost = 0
    elif price and "input_tokens" in usage and "output_tokens" in usage:
        cost = price[0] * usage["input_tokens"] + price[1] * usage["output_tokens"]
    calls.append({"stage": stage, "model": model, "tokens": tokens, "cost_usd": cost})


def total_if_known(values: list):
    return sum(values) if all(v is not None for v in values) else None
