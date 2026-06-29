"""Grounded summary: demo mode (keyless), refusal, and grounding guarantees."""

from __future__ import annotations

import pytest

from rag.answer import REFUSAL_TEXT, DemoProvider, get_provider, summarize
from rag.retrieve import Retriever


@pytest.fixture(autouse=True)
def _clear_llm_env(monkeypatch):
    """Ensure no real provider is selected during tests."""
    for var in (
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "RAG_DEMO_MODE",
    ):
        monkeypatch.delenv(var, raising=False)


def test_demo_mode_no_key():
    """With no API key and no flags, we still get a grounded, cited summary."""
    provider = get_provider()
    assert isinstance(provider, DemoProvider)

    result = Retriever().search("brass sconces under $400 for a coastal project", k=5)
    # (Retriever() here builds/loads the on-disk catalog; CI builds it first.)
    answer = summarize(result, provider=provider)

    assert not answer.refused
    assert answer.provider == "demo"
    assert answer.citations  # cites SKUs
    # Every citation is a real retrieved SKU, and the top one appears in the text.
    retrieved = {h.product.sku for h in result.hits}
    assert set(answer.citations) <= retrieved
    assert result.hits[0].product.sku in answer.text


def test_no_match_refuses(retriever: Retriever):
    """Impossible constraint -> refusal, no citations, model never invoked."""
    result = retriever.search("brass sconce under $1", k=5)
    assert result.hits == []
    answer = summarize(result)
    assert answer.refused
    assert answer.citations == []
    assert answer.text == REFUSAL_TEXT


def test_demo_summary_is_grounded(retriever: Retriever):
    """Demo text only references retrieved SKUs (no invented products)."""
    result = retriever.search("crystal chandelier for a glam dining room", k=4)
    answer = summarize(result, provider=DemoProvider())
    cited_in_text = [h.product.sku for h in result.hits if h.product.sku in answer.text]
    assert cited_in_text  # at least the top picks are cited
    assert set(answer.citations) == {h.product.sku for h in result.hits}


def test_demo_is_deterministic(retriever: Retriever):
    result = retriever.search("warm modern table lamp under $250", k=5)
    a = summarize(result, provider=DemoProvider())
    b = summarize(result, provider=DemoProvider())
    assert a.text == b.text
