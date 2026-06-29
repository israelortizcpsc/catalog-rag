"""Catalog shape, embedding dims, and reproducibility."""

from __future__ import annotations

import build_catalog

from rag.catalog import Catalog
from rag.embed import EMBED_DIM
from rag.vocab import CATEGORIES, FINISHES


def test_reproducible_catalog():
    """Same seed -> identical catalog content (the reproducibility guarantee)."""
    a = [p.__dict__ for p in build_catalog.build_products(seed=7)]
    b = [p.__dict__ for p in build_catalog.build_products(seed=7)]
    assert a == b
    # A different seed should generally differ (sanity check the seed matters).
    c = [p.__dict__ for p in build_catalog.build_products(seed=8)]
    assert a != c


def test_catalog_shape_and_dims(catalog: Catalog):
    n = len(catalog)
    assert n == catalog.meta["count"] > 100
    assert catalog.embeddings.shape == (n, EMBED_DIM)
    assert catalog.meta["embed_dim"] == EMBED_DIM


def test_products_are_well_formed(catalog: Catalog):
    skus = set()
    for p in catalog.items:
        assert p.sku and p.sku not in skus  # unique SKUs
        skus.add(p.sku)
        assert p.price > 0
        assert p.category in CATEGORIES
        assert p.finish in FINISHES
        assert p.styles and p.rooms  # always have some fuzzy signal


def test_every_finish_and_category_present(catalog: Catalog):
    """Filter queries on any single finish/category must have candidates."""
    finishes = {p.finish for p in catalog.items}
    categories = {p.category for p in catalog.items}
    assert finishes == set(FINISHES)
    assert categories == set(CATEGORIES)
