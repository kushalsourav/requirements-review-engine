import pytest


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    """Keep tests offline when pytest runs inside a worker with live model settings."""
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_FALLBACKS", "EXTRACTOR", "AGENT_PLAN",
                "AGENT_SELF_REVIEW", "AUDIT", "VERIFY", "REPORT", "HUMAN_REVIEW"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_PRICING", "off")
