"""Provider-agnostic JSON completion.

LLM_PROVIDER = openrouter | gemini | anthropic | openai | bedrock   (LLM_MODEL overrides the default model id)
SDKs are imported lazily so only the one you use has to be installed.

Every call records `last_call` (model, latency, tokens, finish reason, raw response preview)
so the pipeline can log and display exactly what happened.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Protocol

log = logging.getLogger("reviewer.llm")

DEFAULT_MODELS = {
    "openrouter": "nvidia/nemotron-3-nano-30b-a3b:free",
    "gemini": "gemini-3.5-flash",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4.1-mini",
    "bedrock": "anthropic.claude-sonnet-4-5-20250929-v1:0",
}
PREVIEW = 1500


def configured_provider() -> str:
    explicit = os.environ.get("LLM_PROVIDER")
    if explicit is not None:
        return explicit.lower()
    return "openrouter" if os.environ.get("OPENROUTER_API_KEY") else ""


class LLMError(RuntimeError):
    """Carries the provider's full error body and call metadata up to the pipeline."""

    def __init__(self, message: str, info: dict):
        super().__init__(message)
        self.info = info


class LLM(Protocol):
    name: str
    last_call: dict

    def complete_json(self, system: str, user: str) -> dict: ...


def describe_error(exc: Exception) -> dict:
    """Pull status code and the provider's full error body out of any SDK exception."""
    info: dict = {"type": type(exc).__name__, "message": str(exc)[:2000]}
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status is not None:
        info["status"] = status
    body = getattr(exc, "body", None)
    if body is None:
        resp = getattr(exc, "response", None)
        try:
            body = resp.json() if resp is not None else None
        except Exception:  # noqa: BLE001
            body = getattr(resp, "text", None)
    if body is not None:
        info["body"] = body
    if isinstance(exc, LLMError):
        info.update(exc.info)
    return info


def _parse_json(text: str) -> dict:
    # Reasoning models (e.g. Nemotron) may prepend their thinking; drop it before looking for JSON.
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S)
    if fenced:
        cleaned = fenced.group(1)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise LLMError("model returned no JSON object", {"raw_preview": (text or "")[:PREVIEW]})
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"model returned invalid JSON: {e}", {"raw_preview": (text or "")[:PREVIEW]}) from e


def _with_retry(fn, attempts: int = 3):
    """Free tiers rate-limit often (HTTP 429). Retry with backoff before giving up."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if i == attempts - 1 or status not in (429, 500, 502, 503, 504):
                raise
            wait = 2 * 2 ** i
            log.warning("LLM call got %s, retry %d/%d in %ss", status, i + 1, attempts - 1, wait)
            time.sleep(wait)


class _Base:
    name: str
    model: str

    def _record(self, started: float, text: str, usage: dict | None, finish: str | None) -> None:
        self.last_call = {
            "model": self.name, "latency_ms": round((time.perf_counter() - started) * 1000),
            "usage": usage or {}, "finish_reason": finish, "response_chars": len(text or ""),
            "raw_preview": (text or "")[:PREVIEW],
        }
        log.info("LLM %s · %sms · tokens %s · finish %s", self.name, self.last_call["latency_ms"],
                 self.last_call["usage"], finish)
        log.debug("LLM raw response:\n%s", text)

    def _call(self, system: str, user: str, fn) -> dict:
        self.last_call = {"model": self.name, "prompt_chars": len(system) + len(user)}
        log.debug("LLM prompt (%d chars):\n%s\n---\n%s", len(system) + len(user), system, user)
        started = time.perf_counter()
        try:
            text, usage, finish = fn()
        except Exception as exc:
            self.last_call["latency_ms"] = round((time.perf_counter() - started) * 1000)
            raise
        self._record(started, text, usage, finish)
        self.last_call["prompt_chars"] = len(system) + len(user)
        try:
            return _parse_json(text)
        except LLMError as e:
            e.info.update(self.last_call)
            raise


class _OpenAICompatible(_Base):
    extra: dict = {}

    def complete_json(self, system: str, user: str) -> dict:
        def go():
            r = _with_retry(lambda: self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **self.extra,
            ))
            ch = r.choices[0] if r.choices else None
            usage = r.usage.model_dump() if getattr(r, "usage", None) else None
            return (ch.message.content if ch else "") or "", usage, getattr(ch, "finish_reason", None)
        return self._call(system, user, go)


class OpenRouterLLM(_OpenAICompatible):
    """OpenRouter is OpenAI-compatible: same SDK, different base URL and key.
    No response_format: many free models reject it; the prompt asks for JSON and _parse_json extracts it."""

    def __init__(self, model: str):
        import openai
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("OPENROUTER_API_KEY is not set", {"model": f"openrouter:{model}"})
        self.client = openai.OpenAI(base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"), api_key=key,
                                    default_headers={"X-Title": "Requirements Review Engine"})
        self.model, self.name = model, f"openrouter:{model}"


class OpenAILLM(_OpenAICompatible):
    extra = {"response_format": {"type": "json_object"}}

    def __init__(self, model: str):
        import openai
        self.client, self.model, self.name = openai.OpenAI(), model, f"openai:{model}"


class GeminiLLM(_Base):
    def __init__(self, model: str):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set", {"model": f"gemini:{model}"})
        self.client, self.model, self.name = genai.Client(api_key=key), model, f"gemini:{model}"

    def complete_json(self, system: str, user: str) -> dict:
        from google.genai import types

        def go():
            r = _with_retry(lambda: self.client.models.generate_content(
                model=self.model, contents=user,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0,
                                                   response_mime_type="application/json"),
            ))
            um = getattr(r, "usage_metadata", None)
            usage = {"prompt_tokens": getattr(um, "prompt_token_count", None),
                     "completion_tokens": getattr(um, "candidates_token_count", None)} if um else None
            finish = str(r.candidates[0].finish_reason) if getattr(r, "candidates", None) else None
            return r.text or "", usage, finish
        return self._call(system, user, go)


class AnthropicLLM(_Base):
    def __init__(self, model: str):
        import anthropic
        self.client, self.model, self.name = anthropic.Anthropic(), model, f"anthropic:{model}"

    def complete_json(self, system: str, user: str) -> dict:
        def go():
            # Current Anthropic SDKs no longer take `temperature`.
            m = self.client.messages.create(model=self.model, max_tokens=4096, system=system,
                                            messages=[{"role": "user", "content": user}])
            text = "".join(b.text for b in m.content if b.type == "text")
            return text, {"prompt_tokens": m.usage.input_tokens, "completion_tokens": m.usage.output_tokens}, m.stop_reason
        return self._call(system, user, go)


class BedrockLLM(_Base):
    def __init__(self, model: str):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        self.model, self.name = model, f"bedrock:{model}"

    def complete_json(self, system: str, user: str) -> dict:
        def go():
            r = self.client.converse(modelId=self.model, system=[{"text": system}],
                                     messages=[{"role": "user", "content": [{"text": user}]}],
                                     inferenceConfig={"maxTokens": 4096, "temperature": 0})
            text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            u = r.get("usage", {})
            return text, {"prompt_tokens": u.get("inputTokens"), "completion_tokens": u.get("outputTokens")}, r.get("stopReason")
        return self._call(system, user, go)


def get_llm() -> LLM:
    provider = os.environ.get("LLM_PROVIDER", "openrouter").lower()
    model = os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    cls = {"openrouter": OpenRouterLLM, "gemini": GeminiLLM, "anthropic": AnthropicLLM,
           "openai": OpenAILLM, "bedrock": BedrockLLM}.get(provider)
    if cls is None:
        raise ValueError(f"unknown LLM_PROVIDER {provider!r}")
    return cls(model)
