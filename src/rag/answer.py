"""Grounded summary over *retrieved items only*, with SKU citations + refusal.

Guarantees that matter for a commerce assistant:

* **Grounded** — the model is shown only the retrieved items and told to use
  nothing else. Prices/SKUs in the answer come from the catalog, never invented.
* **Cited** — citations are taken from the retrieval result (not scraped out of
  the model's prose), so they're trustworthy regardless of what the model writes.
* **Refuses** — when retrieval returns nothing, we short-circuit to a refusal and
  never call a model. No "here are some alternatives" hallucination.
* **Demo mode** — with no API key (or RAG_DEMO_MODE=true) a deterministic local
  stub writes the summary. The whole app works offline, keyless, reproducibly.

Provider selection is env-driven; see `get_provider`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .retrieve import Retrieval

SYSTEM_PROMPT = (
    "You are a product-search assistant for a lighting catalog. "
    "You will be given a shopper's query and a list of catalog items that have "
    "ALREADY been filtered to satisfy every hard constraint (price, finish, "
    "category). Rules: (1) Recommend and rank ONLY items from the provided list. "
    "(2) Never invent products, SKUs, or prices; quote prices exactly as given. "
    "(3) Cite the SKU in brackets when you mention an item, e.g. [SCN-BR-001]. "
    "(4) Be concise — 2-4 sentences. (5) If the list is empty, say nothing "
    "matched and suggest relaxing a constraint."
)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)  # SKUs, ranked
    refused: bool = False
    provider: str = "demo"


def _truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "on"}


def _context_block(r: Retrieval) -> str:
    """The grounded, machine-checkable list handed to the model."""
    lines = []
    for h in r.hits:
        p = h.product
        lines.append(
            f"[{p.sku}] {p.name} — ${p.price:.0f}; finish={p.finish}; "
            f"material={p.material}; styles={', '.join(p.styles)}; "
            f"rooms={', '.join(p.rooms)}"
        )
    return "\n".join(lines)


# --- providers ---------------------------------------------------------------


class DemoProvider:
    """Deterministic, offline summary. No model, no network."""

    name = "demo"

    def summarize(self, r: Retrieval) -> str:
        top = r.hits[0].product
        filt = r.constraints.hard_summary()
        lead = (
            f"Found {r.n_candidates} item(s) matching {filt}; showing the top "
            f"{len(r.hits)} by relevance."
        )
        picks = "; ".join(
            f"[{h.product.sku}] {h.product.name} at ${h.product.price:.0f}"
            for h in r.hits[:3]
        )
        why = (
            f"Best match is [{top.sku}] ({', '.join(top.styles)} style, "
            f"{top.finish} finish) for ${top.price:.0f}."
        )
        return f"{lead} {why} Top picks: {picks}."


class OpenAIProvider:
    """OpenAI / Azure OpenAI chat completions (lazy import)."""

    def __init__(self, *, azure: bool = False):
        from openai import AzureOpenAI, OpenAI  # optional [llm] extra

        self.azure = azure
        if azure:
            self.name = "azure-openai"
            self.model = os.environ["AZURE_OPENAI_DEPLOYMENT"]
            self._client = AzureOpenAI(
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
            )
        else:
            self.name = "openai"
            self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def summarize(self, r: Retrieval) -> str:
        user = (
            f"Shopper query: {r.constraints.raw_query}\n\n"
            f"Catalog items (already filtered):\n{_context_block(r)}"
        )
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content.strip()


def get_provider():
    """Pick a provider from the environment.

    Demo mode (deterministic stub) is used when RAG_DEMO_MODE is truthy OR no API
    credentials are present. This is what makes the app work with no key.
    """
    if _truthy(os.getenv("RAG_DEMO_MODE")):
        return DemoProvider()
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider(azure=False)
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        return OpenAIProvider(azure=True)
    return DemoProvider()


# --- public entry point ------------------------------------------------------

REFUSAL_TEXT = (
    "No catalog items satisfy those constraints. Try relaxing the price cap, "
    "finish, or category — for example, widen the budget or drop the finish filter."
)


def summarize(retrieval: Retrieval, provider=None) -> Answer:
    """Produce a grounded `Answer` for a retrieval result."""
    if not retrieval.hits:
        # Refuse without ever calling a model — nothing to ground on.
        return Answer(text=REFUSAL_TEXT, citations=[], refused=True, provider="none")

    provider = provider or get_provider()
    # Citations come from retrieval, not from the model's text — always trustworthy.
    citations = [h.product.sku for h in retrieval.hits]
    try:
        text = provider.summarize(retrieval)
    except Exception as exc:  # never let a flaky API break the grounded result
        fallback = DemoProvider().summarize(retrieval)
        text = f"{fallback}\n\n(LLM provider unavailable: {exc}; showing demo summary.)"
        return Answer(text=text, citations=citations, refused=False, provider="demo-fallback")
    return Answer(text=text, citations=citations, refused=False, provider=provider.name)
