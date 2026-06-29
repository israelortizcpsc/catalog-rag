"""Deterministic hard-constraint parser.

Turns a free-text query into a `Constraints` object. Constraints split into two
kinds:

* **Hard** (price_min/max, finish, category, material) — authoritative filters
  the retriever must never violate. Parsing them with regex/vocab lookups (not an
  LLM) is the whole point: it's predictable, testable, and can't hallucinate a
  budget.
* **Soft** (styles, rooms) — fuzzy intent ("coastal", "warm", "for a bedroom")
  handed to the semantic stage as ranking signal, never as a hard cut.

No external calls; pure function of the input string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .vocab import (
    CATEGORY_FORMS,
    FINISH_FORMS,
    MATERIAL_FORMS,
    ROOMS,
    STYLES,
)


@dataclass
class Constraints:
    raw_query: str
    price_min: float | None = None
    price_max: float | None = None
    finish: str | None = None
    category: str | None = None
    material: str | None = None
    styles: list[str] = field(default_factory=list)
    rooms: list[str] = field(default_factory=list)

    def hard_summary(self) -> str:
        """Human-readable one-liner of the hard filters (for the UI / summaries)."""
        bits: list[str] = []
        if self.category:
            bits.append(self.category)
        if self.finish:
            bits.append(f"{self.finish} finish")
        if self.material:
            bits.append(self.material)
        if self.price_min is not None and self.price_max is not None:
            bits.append(f"${self.price_min:.0f}–${self.price_max:.0f}")
        elif self.price_max is not None:
            bits.append(f"≤ ${self.price_max:.0f}")
        elif self.price_min is not None:
            bits.append(f"≥ ${self.price_min:.0f}")
        return ", ".join(bits) if bits else "no hard filters"


# --- price parsing -----------------------------------------------------------

# A money amount: optional $, digits with optional commas/decimal, optional k.
_AMOUNT = r"\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(k\b)?"


def _to_float(num: str, k: str | None) -> float:
    val = float(num.replace(",", ""))
    if k:
        val *= 1000.0
    return val


def _find(pattern: str, text: str) -> re.Match | None:
    return re.search(pattern, text)


def _parse_price(text: str, c: Constraints) -> None:
    # between A and B  /  A to B  /  A - B   (a range -> both bounds)
    m = _find(rf"(?:between\s+)?{_AMOUNT}\s*(?:-|–|to|and)\s*{_AMOUNT}", text)
    if m and ("between" in text or "-" in m.group(0) or "–" in m.group(0)
              or " to " in m.group(0) or " and " in m.group(0)):
        a = _to_float(m.group(1), m.group(2))
        b = _to_float(m.group(3), m.group(4))
        c.price_min, c.price_max = min(a, b), max(a, b)
        return

    # upper bound
    m = _find(rf"(?:under|below|less than|cheaper than|up to|no more than|at most|≤|<=|<)\s*{_AMOUNT}", text)
    if m:
        c.price_max = _to_float(m.group(1), m.group(2))

    # lower bound
    m = _find(rf"(?:over|above|more than|at least|starting at|≥|>=|>)\s*{_AMOUNT}", text)
    if m:
        c.price_min = _to_float(m.group(1), m.group(2))

    # "around / about / ~ X" -> a ±15% band (still a hard window, but generous)
    if c.price_min is None and c.price_max is None:
        m = _find(rf"(?:around|about|approximately|~|near)\s*{_AMOUNT}", text)
        if m:
            target = _to_float(m.group(1), m.group(2))
            c.price_min, c.price_max = round(target * 0.85, 2), round(target * 1.15, 2)


# --- attribute parsing -------------------------------------------------------


def _match_vocab(text: str, forms: list[tuple[str, str]]) -> str | None:
    """Return the canonical value whose surface form appears first (forms are
    pre-sorted longest-first so 'wall sconce' beats 'sconce', 'matte black'
    beats 'black')."""
    for surface, canon in forms:
        if re.search(rf"\b{re.escape(surface)}\b", text):
            return canon
    return None


def parse_constraints(query: str) -> Constraints:
    """Parse a natural-language query into hard + soft constraints."""
    text = " " + query.lower().strip() + " "
    c = Constraints(raw_query=query)

    _parse_price(text, c)
    c.finish = _match_vocab(text, FINISH_FORMS)
    c.category = _match_vocab(text, CATEGORY_FORMS)
    c.material = _match_vocab(text, MATERIAL_FORMS)
    c.styles = [s for s in STYLES if re.search(rf"\b{re.escape(s)}\b", text)]
    c.rooms = [r for r in ROOMS if re.search(rf"\b{re.escape(r)}\b", text)]
    return c
