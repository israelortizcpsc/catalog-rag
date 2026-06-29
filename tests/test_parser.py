"""Deterministic constraint extraction."""

from __future__ import annotations

import pytest

from rag.parse import parse_constraints


def test_parser_extracts():
    c = parse_constraints("brass sconces under $400 for a coastal project")
    assert c.finish == "brass"
    assert c.category == "sconce"
    assert c.price_max == 400
    assert c.price_min is None
    assert "coastal" in c.styles


def test_between_range():
    c = parse_constraints("matte black pendant between $150 and $300 for a kitchen")
    assert c.finish == "matte black"
    assert c.category == "pendant"
    assert c.price_min == 150
    assert c.price_max == 300
    assert "kitchen" in c.rooms


@pytest.mark.parametrize(
    "query, expect_min, expect_max",
    [
        ("chrome chandelier over $500", 500, None),
        ("anything under 1.2k", None, 1200),
        ("lamps less than $250", None, 250),
        ("fixtures at least 300 dollars", 300, None),
        ("pendant $200-$450", 200, 450),
        ("around $300 sconce", 255.0, 345.0),  # ±15% band
    ],
)
def test_price_patterns(query, expect_min, expect_max):
    c = parse_constraints(query)
    assert c.price_min == expect_min
    assert c.price_max == expect_max


def test_longest_form_wins():
    # "matte black" must beat the substring "black"; "wall sconce" beat "sconce".
    c = parse_constraints("a matte black wall sconce")
    assert c.finish == "matte black"
    assert c.category == "sconce"


def test_no_constraints():
    c = parse_constraints("something cozy for the evenings")
    assert c.price_min is None and c.price_max is None
    assert c.finish is None and c.category is None and c.material is None
