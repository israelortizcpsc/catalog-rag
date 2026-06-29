"""Catalog RAG — Streamlit UI.

Query box -> deterministic constraint parse -> hard-filtered + semantically
ranked results -> grounded, cited summary. Runs keyless in demo mode.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make `rag` importable when running straight from a checkout (no install).
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag.answer import get_provider, summarize  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402

st.set_page_config(page_title="Catalog RAG", page_icon="💡", layout="wide")


@st.cache_resource(show_spinner="Loading catalog + embeddings…")
def _retriever() -> Retriever:
    return Retriever()


def main() -> None:
    st.title("💡 Catalog RAG — grounded product search")
    st.caption(
        "Hybrid retrieval: **hard filters** (price / finish / category) are applied "
        "first and always hold; **local embeddings** rank the rest. The summary "
        "cites SKUs and only describes retrieved items."
    )

    retriever = _retriever()
    provider = get_provider()

    with st.sidebar:
        st.header("Settings")
        k = st.slider("Max results", 3, 20, 8)
        st.markdown(f"**Catalog:** {len(retriever.catalog)} items")
        st.markdown(f"**Embeddings:** `{retriever.catalog.meta.get('embed_backend')}`")
        st.markdown(f"**Summary provider:** `{provider.name}`")
        if provider.name == "demo":
            st.info("Demo mode — no API key needed. Set OPENAI_API_KEY + "
                    "RAG_DEMO_MODE=false for LLM summaries.")
        st.markdown("---")
        st.markdown("**Try:**")
        examples = [
            "brass sconces under $400 for a coastal project",
            "matte black pendant between $150 and $300 for a kitchen",
            "crystal chandelier for a glam dining room",
            "warm modern floor lamp under $250",
        ]
        for ex in examples:
            if st.button(ex, key=ex, use_container_width=True):
                st.session_state["query"] = ex

    query = st.text_input(
        "What are you looking for?",
        key="query",
        placeholder="e.g. brass sconces under $400 for a coastal project",
    )

    if not query:
        st.stop()

    result = retriever.search(query, k=k)
    answer = summarize(result, provider=provider)
    c = result.constraints

    # Show what we parsed — transparency about the authoritative filters.
    st.subheader("Parsed hard constraints")
    cols = st.columns(5)
    cols[0].metric("Category", c.category or "—")
    cols[1].metric("Finish", c.finish or "—")
    cols[2].metric("Material", c.material or "—")
    cols[3].metric("Min $", f"{c.price_min:.0f}" if c.price_min is not None else "—")
    cols[4].metric("Max $", f"{c.price_max:.0f}" if c.price_max is not None else "—")
    if c.styles or c.rooms:
        st.caption("Soft signals (semantic only): "
                   + ", ".join(c.styles + c.rooms))

    # Grounded summary / refusal.
    st.subheader("Summary")
    if answer.refused:
        st.warning(answer.text)
        st.stop()
    st.success(answer.text)
    st.caption("Cited: " + ", ".join(answer.citations))

    # Results table.
    st.subheader(f"Results ({len(result.hits)} of {result.n_candidates} that passed filters)")
    for h in result.hits:
        p = h.product
        with st.container(border=True):
            top = st.columns([3, 1, 1])
            top[0].markdown(f"**{p.name}**  \n`{p.sku}` · {p.collection} collection")
            top[1].metric("Price", f"${p.price:.0f}")
            top[2].metric("Match", f"{h.score:.2f}")
            st.caption(
                f"{p.category} · {p.finish} · {p.material} · "
                f"styles: {', '.join(p.styles)} · rooms: {', '.join(p.rooms)}"
            )


if __name__ == "__main__":
    main()
