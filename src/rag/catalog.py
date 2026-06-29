"""Catalog schema, on-disk layout, and loader.

On disk (both regenerable from a seed, so they are git-ignored):
    data/catalog.json     metadata + list of product dicts
    data/embeddings.npz    float32 matrix, row i == embedding of items[i]

`load_catalog()` is the single entry point used by retrieval and the app. If the
artifacts are missing it builds them on the fly (handy for a fresh deploy), so
the app is runnable with nothing but the repo checked out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CATALOG_JSON = DATA_DIR / "catalog.json"
EMBEDDINGS_NPZ = DATA_DIR / "embeddings.npz"


@dataclass
class Product:
    sku: str
    name: str
    collection: str
    category: str
    finish: str
    material: str
    price: float
    styles: list[str] = field(default_factory=list)
    rooms: list[str] = field(default_factory=list)

    def document(self) -> str:
        """The natural-language text that gets embedded. Includes the fuzzy
        signal (styles, rooms, material) the semantic stage relies on."""
        return (
            f"{self.name}. {self.collection} collection {self.category}. "
            f"{self.finish} finish, {self.material}. "
            f"Style: {', '.join(self.styles)}. Rooms: {', '.join(self.rooms)}."
        )

    @classmethod
    def from_dict(cls, d: dict) -> Product:
        return cls(
            sku=d["sku"],
            name=d["name"],
            collection=d["collection"],
            category=d["category"],
            finish=d["finish"],
            material=d["material"],
            price=float(d["price"]),
            styles=list(d.get("styles", [])),
            rooms=list(d.get("rooms", [])),
        )


@dataclass
class Catalog:
    items: list[Product]
    embeddings: np.ndarray  # shape (len(items), dim), L2-normalized rows
    meta: dict

    def __len__(self) -> int:
        return len(self.items)


def _build_if_missing() -> None:
    if CATALOG_JSON.exists() and EMBEDDINGS_NPZ.exists():
        return
    # Imported lazily to avoid a circular import (build_catalog imports catalog).
    import sys
    from importlib import import_module

    sys.path.insert(0, str(DATA_DIR))
    import_module("build_catalog").main()


def load_catalog(auto_build: bool = True) -> Catalog:
    if auto_build:
        _build_if_missing()
    if not (CATALOG_JSON.exists() and EMBEDDINGS_NPZ.exists()):
        raise FileNotFoundError(
            "Catalog artifacts missing. Run `make data` (or `python data/build_catalog.py`)."
        )
    payload = json.loads(CATALOG_JSON.read_text())
    items = [Product.from_dict(d) for d in payload["items"]]
    embeddings = np.load(EMBEDDINGS_NPZ)["vectors"]
    if embeddings.shape[0] != len(items):
        raise ValueError("Embedding row count does not match number of catalog items.")
    return Catalog(items=items, embeddings=embeddings, meta=payload["meta"])
