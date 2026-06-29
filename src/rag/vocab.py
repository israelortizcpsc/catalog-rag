"""Controlled vocabularies for the lighting catalog.

Single source of truth shared by the catalog generator (`data/build_catalog.py`)
and the constraint parser (`parse.py`) so the two can never drift — a finish the
parser recognizes is always a finish that exists in the catalog.

Each vocab maps a canonical value to the set of surface forms (synonyms /
spellings) a user might type. Canonical values are what gets stored on products
and compared during hard filtering.
"""

from __future__ import annotations

# category -> synonyms (singular/plural and common phrasings)
CATEGORIES: dict[str, list[str]] = {
    "sconce": ["sconce", "sconces", "wall sconce", "wall light", "wall lamp"],
    "pendant": ["pendant", "pendants", "pendant light"],
    "chandelier": ["chandelier", "chandeliers"],
    "flush mount": ["flush mount", "flush-mount", "flushmount", "ceiling light", "ceiling fixture"],
    "table lamp": ["table lamp", "table lamps", "desk lamp"],
    "floor lamp": ["floor lamp", "floor lamps", "standing lamp"],
}

# finish -> synonyms
FINISHES: dict[str, list[str]] = {
    "brass": ["brass", "antique brass", "aged brass"],
    "brushed nickel": ["brushed nickel", "nickel", "satin nickel"],
    "matte black": ["matte black", "black", "flat black"],
    "bronze": ["bronze", "oil-rubbed bronze", "oil rubbed bronze"],
    "chrome": ["chrome", "polished chrome"],
    "polished gold": ["polished gold", "gold", "brushed gold"],
}

# material -> synonyms
MATERIALS: dict[str, list[str]] = {
    "metal": ["metal"],
    "glass": ["glass", "seeded glass", "frosted glass"],
    "crystal": ["crystal"],
    "ceramic": ["ceramic"],
    "wood": ["wood", "wooden", "rattan", "woven"],
    "linen": ["linen", "fabric shade"],
}

# style tags used both as product attributes and as free-text fuzzy signal
STYLES: list[str] = [
    "coastal",
    "modern",
    "traditional",
    "industrial",
    "transitional",
    "farmhouse",
    "art deco",
    "minimalist",
    "rustic",
    "glam",
]

# room / use tags
ROOMS: list[str] = [
    "living room",
    "bedroom",
    "kitchen",
    "bathroom",
    "entryway",
    "dining room",
    "office",
    "hallway",
]


def _invert(vocab: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Flatten {canonical: [surface forms]} to [(surface, canonical)] sorted by
    descending surface length so multi-word forms match before single words."""
    pairs = [(surface, canon) for canon, forms in vocab.items() for surface in forms]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


CATEGORY_FORMS = _invert(CATEGORIES)
FINISH_FORMS = _invert(FINISHES)
MATERIAL_FORMS = _invert(MATERIALS)
