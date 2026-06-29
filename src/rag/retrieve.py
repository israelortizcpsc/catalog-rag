"""Hybrid retrieval: hard filters FIRST, then semantic ranking on the survivors.

This ordering is the design's reason for existing. Pure vector search can drift —
ask for "brass sconces under $400" and a $900 polished-gold fixture that *looks*
similar in embedding space can rank highly. Here, the hard constraints from
`parse_constraints` remove every non-conforming item before any similarity is
computed, so a returned result can never violate a parsed constraint (see
`tests/test_retrieve.py::test_constraints_always_hold`). Semantics only reorder
what already qualifies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog, Product, load_catalog
from .embed import get_embedder
from .parse import Constraints, parse_constraints

# Map the backend recorded at build time to an embedder preference, so the query
# is embedded with the SAME model the catalog was — otherwise cosine scores are
# meaningless.
_BACKEND_TO_PREF = {"sentence-transformers": "st", "hashing": "hashing"}


@dataclass
class Hit:
    product: Product
    score: float  # cosine similarity in [-1, 1]


@dataclass
class Retrieval:
    query: str
    constraints: Constraints
    hits: list[Hit]
    n_candidates: int  # how many items passed the hard filters


def _passes(product: Product, c: Constraints) -> bool:
    """True iff the product satisfies every HARD constraint."""
    if c.price_max is not None and product.price > c.price_max:
        return False
    if c.price_min is not None and product.price < c.price_min:
        return False
    if c.finish is not None and product.finish != c.finish:
        return False
    if c.category is not None and product.category != c.category:
        return False
    if c.material is not None and product.material != c.material:
        return False
    return True


class Retriever:
    def __init__(self, catalog: Catalog | None = None):
        self.catalog = catalog or load_catalog()
        pref = _BACKEND_TO_PREF.get(self.catalog.meta.get("embed_backend", ""), "auto")
        self.embedder = get_embedder(pref)

    def search(self, query: str, k: int = 8) -> Retrieval:
        constraints = parse_constraints(query)

        # 1) Hard filter — authoritative. Keep original indices to slice embeddings.
        candidate_idx = [i for i, p in enumerate(self.catalog.items) if _passes(p, constraints)]

        if not candidate_idx:
            return Retrieval(query, constraints, hits=[], n_candidates=0)

        # 2) Semantic rank over survivors only.
        qvec = self.embedder.encode([query])[0]  # already L2-normalized
        cand_vecs = self.catalog.embeddings[candidate_idx]
        sims = cand_vecs @ qvec  # cosine, since both sides are unit-norm
        order = np.argsort(-sims)[:k]

        hits = [
            Hit(product=self.catalog.items[candidate_idx[j]], score=float(sims[j]))
            for j in order
        ]
        return Retrieval(query, constraints, hits=hits, n_candidates=len(candidate_idx))


def search(query: str, k: int = 8, catalog: Catalog | None = None) -> Retrieval:
    """Convenience one-shot search (builds a Retriever each call)."""
    return Retriever(catalog).search(query, k=k)
