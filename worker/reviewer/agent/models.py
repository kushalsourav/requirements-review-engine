"""Chat models for the agent (LangChain), plus a scripted model for tests.

Same LLM_PROVIDER / LLM_MODEL settings as the single-call extractor.
Tool calling is required: some free OpenRouter models don't support it; the harness
then falls back to the rules extractor and the log says why.
"""
from __future__ import annotations

import os
from typing import Any, Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from ..llm import DEFAULT_MODELS


def get_chat_model(session_id: str | None = None, provider: str | None = None,
                   model: str | None = None) -> tuple[BaseChatModel, str]:
    """Primary model from LLM_PROVIDER / LLM_MODEL, or an explicit provider + model (fallbacks)."""
    if provider:
        provider = provider.lower()
        model = model or DEFAULT_MODELS.get(provider)
    else:
        provider = os.environ.get("LLM_PROVIDER", "openrouter").lower()
        model = os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    if provider == "scripted":
        # Offline UI check only: replays a fixed script written for the sample MSA. Not a model.
        from .scripts import msa_script
        return (ScriptedChatModel(script=msa_script(), delay=float(os.environ.get("SCRIPTED_DELAY", "0")),
                                  fail_at=int(os.environ.get("SCRIPTED_429_AT", "0"))),
                "scripted-replay (not a model)")
    if provider == "openrouter":
        # Dedicated integration (langchain-openrouter), per the LangChain docs: reasoning comes back as
        # reasoning content, provider routing / data policy are first-class, and every call of one review
        # is grouped under one session id in OpenRouter.
        from langchain_openrouter import ChatOpenRouter
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        kwargs: dict = {
            "model": model, "api_key": key, "temperature": 0,
            "max_retries": 0,                      # the harness retries rate limits itself, visibly
            "app_title": "Requirements Review Engine",
            "app_url": os.environ.get("OPENROUTER_APP_URL", "https://github.com/kushalsourav"),
        }
        if base := os.environ.get("OPENROUTER_BASE_URL"):
            kwargs["base_url"] = base
        if session_id:
            kwargs["session_id"] = session_id[:256]
        effort = os.environ.get("OPENROUTER_REASONING_EFFORT", "low")
        if effort != "off":
            kwargs["reasoning"] = {"effort": effort, "summary": os.environ.get("OPENROUTER_REASONING_SUMMARY", "auto")}
        provider_prefs: dict = {}
        if dc := os.environ.get("OPENROUTER_DATA_COLLECTION"):     # "deny" = only providers that don't store/train
            provider_prefs["data_collection"] = dc
        if sort := os.environ.get("OPENROUTER_PROVIDER_SORT"):      # price | throughput | latency
            provider_prefs["sort"] = sort
        if provider_prefs:
            kwargs["openrouter_provider"] = provider_prefs
        kwargs["request_timeout"] = int(os.environ.get("OPENROUTER_TIMEOUT_MS", "60000"))
        # Caps one reply (reasoning included), so a looping model stops in seconds, not at the timeout
        kwargs["max_tokens"] = int(os.environ.get("AGENT_MAX_OUTPUT_TOKENS", "8000"))
        chat = ChatOpenRouter(**kwargs)
        # With max_retries=0, ChatOpenRouter passes no retry config and the OpenRouter SDK falls back to
        # its own default, which keeps retrying connection errors for minutes. Turn SDK retries off
        # explicitly: the harness owns retries (rate limits) and failover (fallback chain).
        from openrouter.utils import BackoffStrategy, RetryConfig
        chat.client = chat._build_client()
        chat.client.sdk_configuration.retry_config = RetryConfig("none", BackoffStrategy(1, 1, 1, 1), False)
        return chat, f"openrouter:{model}"
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        return ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0, max_retries=0, timeout=60,
                                      include_thoughts=True), f"gemini:{model}"
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0, timeout=60, max_retries=0), f"openai:{model}"
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # pip install langchain-anthropic
        return ChatAnthropic(model=model, max_tokens=4096, max_retries=2), f"anthropic:{model}"
    raise ValueError(f"agent does not support LLM_PROVIDER {provider!r} (use openrouter, gemini, openai or anthropic)")


def split_thinking(msg: AIMessage) -> tuple[str, str]:
    """Return (visible thought, provider reasoning summary) from a model message."""
    thought, reasoning = [], []
    content = msg.content
    if isinstance(content, str):
        thought.append(content)
    else:
        for block in content or []:
            if isinstance(block, str):
                thought.append(block)
            elif isinstance(block, dict):
                t = block.get("type")
                if t in ("thinking", "reasoning"):
                    reasoning.append(block.get("thinking") or block.get("reasoning") or block.get("text") or "")
                elif t == "text":
                    thought.append(block.get("text", ""))
    ak = msg.additional_kwargs or {}
    for key in ("reasoning_content", "reasoning"):
        v = ak.get(key)
        if isinstance(v, str):
            reasoning.append(v)
        elif isinstance(v, dict):
            reasoning.append(v.get("summary") or v.get("text") or "")
    return "\n".join(t for t in thought if t).strip(), "\n".join(r for r in reasoning if r).strip()


class ScriptedChatModel(BaseChatModel):
    """Test double: returns pre-written AIMessages in order. Never used unless a test passes it in."""

    script: list[AIMessage]
    calls: int = 0
    delay: float = 0.0     # seconds per call, to imitate a real model in UI checks
    fail_at: int = 0       # raise a fake 429 on this call number (once), to check rate-limit handling
    failed: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _next(self) -> AIMessage:
        import time
        if self.delay:
            time.sleep(self.delay)
        if self.fail_at and self.calls + 1 == self.fail_at and not self.failed:
            self.failed = True
            err = RuntimeError("429 RESOURCE_EXHAUSTED (scripted test). Please retry in 7s")
            err.status_code = 429  # type: ignore[attr-defined]
            raise err
        msg = self.script[self.calls] if self.calls < len(self.script) else AIMessage(content="(script exhausted)")
        self.calls += 1
        return msg

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def _stream(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        """Stream like a real model: text in small pieces, then the tool calls."""
        msg = self._next()
        text = msg.content if isinstance(msg.content, str) else ""
        words = text.split(" ")
        for i in range(0, len(words), 3):
            piece = " ".join(words[i:i + 3]) + (" " if i + 3 < len(words) else "")
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece, id=msg.id))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
        if msg.additional_kwargs.get("reasoning_content"):
            yield ChatGenerationChunk(message=AIMessageChunk(content="", id=msg.id, additional_kwargs={
                "reasoning_content": msg.additional_kwargs["reasoning_content"]}))
        # Like real providers: name + id first, then the JSON arguments in pieces.
        import json
        for i, c in enumerate(msg.tool_calls or []):
            yield ChatGenerationChunk(message=AIMessageChunk(content="", id=msg.id, tool_call_chunks=[
                {"name": c["name"], "args": "", "id": c["id"], "index": i}]))
            args = json.dumps(c["args"])
            for j in range(0, len(args), 40):
                yield ChatGenerationChunk(message=AIMessageChunk(content="", id=msg.id, tool_call_chunks=[
                    {"name": None, "args": args[j:j + 40], "id": None, "index": i}]))
        yield ChatGenerationChunk(message=AIMessageChunk(content="", id=msg.id, usage_metadata=msg.usage_metadata))



def get_fallback_models(session_id: str | None = None) -> list[tuple[BaseChatModel, str]]:
    """LLM_FALLBACKS="gemini:gemini-3.5-flash,openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    Each entry is provider[:model]; split on the first colon only (OpenRouter ids contain colons).
    Entries that can't be built (e.g. missing API key) are skipped with a warning."""
    import logging
    out = []
    for spec in filter(None, (x.strip() for x in os.environ.get("LLM_FALLBACKS", "").split(","))):
        provider, _, model = spec.partition(":")
        try:
            out.append(get_chat_model(session_id=session_id, provider=provider, model=model or None))
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("reviewer.agent").warning("skipping fallback %s: %s", spec, exc)
    return out
