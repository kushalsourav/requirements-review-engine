import pytest


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    """Keep tests offline when pytest runs inside a worker with live model settings."""
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_FALLBACKS", "EXTRACTOR", "AGENT_PLAN",
                "AGENT_SELF_REVIEW", "AUDIT", "VERIFY", "REPORT", "HUMAN_REVIEW"):
        monkeypatch.delenv(key, raising=False)
    for key in ("EVAL_PROVIDER", "EVAL_MODEL", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_PRICING", "off")
