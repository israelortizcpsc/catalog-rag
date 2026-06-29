"""Hybrid retrieval — the critical invariant: hard constraints always hold."""

from __future__ import annotations

import pytest

from rag.parse import parse_constraints
from rag.retrieve import Retriever, _passes

# A spread of queries exercising every hard-constraint type and combinations.
QUERIES = [
    "brass sconces under $400 for a coastal project",
    "matte black pendant between $150 and $300 for a kitchen",
    "crystal chandelier for a glam dining room",
    "chrome floor lamp over $200",
    "warm modern table lamp under $250",
    "bronze flush mount around $200",
    "polished gold pendant",
    "glass pendant under $500 for the entryway",
]


def test_constraints_always_hold(retriever: Retriever):
    """No returned item may violate any parsed hard constraint. THE test."""
    for q in QUERIES:
        result = retriever.search(q, k=20)
        c = result.constraints
        for hit in result.hits:
            p = hit.product
            if c.price_max is not None:
                assert p.price <= c.price_max, f"{q!r}: {p.sku} ${p.price} > {c.price_max}"
            if c.price_min is not None:
                assert p.price >= c.price_min, f"{q!r}: {p.sku} ${p.price} < {c.price_min}"
            if c.finish is not None:
                assert p.finish == c.finish, f"{q!r}: {p.sku} finish {p.finish} != {c.finish}"
            if c.category is not None:
                assert p.category == c.category, f"{q!r}: {p.sku} category mismatch"
            if c.material is not None:
                assert p.material == c.material, f"{q!r}: {p.sku} material mismatch"
            # And the unified predicate agrees.
            assert _passes(p, c)


def test_brass_under_400_specific(retriever: Retriever):
    result = retriever.search("brass sconces under $400 for a coastal project", k=20)
    assert result.hits, "expected matches for a common query"
    assert all(h.product.finish == "brass" for h in result.hits)
    assert all(h.product.category == "sconce" for h in result.hits)
    assert all(h.product.price <= 400 for h in result.hits)


def test_results_are_ranked(retriever: Retriever):
    result = retriever.search("coastal brass sconce", k=10)
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)  # descending similarity


def test_candidate_count_caps_results(retriever: Retriever):
    result = retriever.search("pendant", k=5)
    assert len(result.hits) <= 5
    assert result.n_candidates >= len(result.hits)


@pytest.mark.parametrize("q", QUERIES)
def test_every_query_respects_parse(retriever: Retriever, q):
    # The retriever's constraints match a standalone parse (no hidden state).
    result = retriever.search(q)
    assert result.constraints == parse_constraints(q)
