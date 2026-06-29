"""Shared fixtures.

Tests use the deterministic **hashing** embedder exclusively: no model download,
fully offline, identical every run. The catalog is built in-memory and never
touches disk, so tests are hermetic and don't clobber a locally built catalog.
"""

from __future__ import annotations

import build_catalog  # data/build_catalog.py (on pythonpath via pyproject)
import pytest

from rag.catalog import Catalog
from rag.embed import EMBED_DIM, HashingEmbedder
from rag.retrieve import Retriever

SEED = 7


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    products = build_catalog.build_products(seed=SEED)
    embedder = HashingEmbedder()
    vectors = embedder.encode([p.document() for p in products])
    meta = {
        "seed": SEED,
        "count": len(products),
        "embed_dim": EMBED_DIM,
        "embed_backend": "hashing",
        "schema_version": 1,
    }
    return Catalog(items=products, embeddings=vectors, meta=meta)


@pytest.fixture(scope="session")
def retriever(catalog: Catalog) -> Retriever:
    return Retriever(catalog=catalog)
