"""Generate a seeded synthetic lighting catalog and precompute embeddings.

Deterministic: same seed -> byte-identical ``catalog.json``. The product content
depends only on a seeded RNG (not on the embedding backend), so reproducibility
holds whether or not sentence-transformers is installed. Embeddings are written
alongside and are deterministic per backend.

Run:  python data/build_catalog.py        (seed from $RAG_SEED, default 7)
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

# Make `rag` importable whether or not the package is pip-installed.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag.catalog import CATALOG_JSON, DATA_DIR, EMBEDDINGS_NPZ, Product  # noqa: E402
from rag.embed import get_embedder  # noqa: E402
from rag.vocab import FINISHES, MATERIALS, STYLES  # noqa: E402

DEFAULT_SEED = int(os.getenv("RAG_SEED", "7"))

# (category, [collections], (price_low, price_high), [plausible materials],
#  [base styles to bias toward], [rooms this category suits])
CATEGORY_SPECS: list[tuple[str, list[str], tuple[int, int], list[str], list[str], list[str]]] = [
    ("sconce", ["Harbor", "Meridian", "Castine", "Beacon", "Drift"],
     (90, 520), ["metal", "glass", "linen"], ["coastal", "transitional"],
     ["bedroom", "bathroom", "hallway", "living room", "entryway"]),
    ("pendant", ["Lumen", "Halcyon", "Foundry", "Orbit", "Marlow"],
     (120, 680), ["glass", "metal", "wood"], ["modern", "industrial"],
     ["kitchen", "dining room", "entryway", "living room"]),
    ("chandelier", ["Versailles", "Cascade", "Astoria", "Gatsby"],
     (380, 1900), ["crystal", "metal", "glass"], ["glam", "art deco", "traditional"],
     ["dining room", "living room", "entryway"]),
    ("flush mount", ["Halo", "Cloud", "Disc"],
     (70, 360), ["glass", "metal"], ["minimalist", "modern"],
     ["bedroom", "hallway", "kitchen", "office", "bathroom"]),
    ("table lamp", ["Bedford", "Saxon", "Lila", "Hearth"],
     (80, 420), ["ceramic", "linen", "metal", "wood"], ["traditional", "transitional"],
     ["bedroom", "living room", "office"]),
    ("floor lamp", ["Tower", "Arc", "Sentinel"],
     (140, 560), ["metal", "linen", "wood"], ["modern", "rustic"],
     ["living room", "office", "bedroom"]),
]

_CAT_CODE = {
    "sconce": "SCN", "pendant": "PND", "chandelier": "CHN",
    "flush mount": "FLM", "table lamp": "TBL", "floor lamp": "FLR",
}
_FINISH_CODE = {
    "brass": "BR", "brushed nickel": "BN", "matte black": "MB",
    "bronze": "BZ", "chrome": "CH", "polished gold": "PG",
}


def _snap_price(value: float) -> float:
    """Snap to retail-looking prices ending in 9 (…49, …99, …149)."""
    base = max(0, int(round(value / 50.0)) * 50 - 1)
    return float(base)


def build_products(seed: int = DEFAULT_SEED) -> list[Product]:
    rng = random.Random(seed)
    finishes = list(FINISHES.keys())
    materials_all = list(MATERIALS.keys())
    products: list[Product] = []
    idx = 0
    for category, collections, (lo, hi), mats, base_styles, rooms in CATEGORY_SPECS:
        for collection in collections:
            # Each finish becomes a variant so every finish is well represented
            # (filter tests need matches for any single-finish query).
            for finish in finishes:
                idx += 1
                material = rng.choice([m for m in mats if m in materials_all] or materials_all)
                price = _snap_price(rng.uniform(lo, hi))
                styles = sorted(
                    {rng.choice(base_styles), rng.choice(STYLES)}
                )
                rooms_pick = sorted(rng.sample(rooms, k=min(len(rooms), rng.randint(2, 3))))
                sku = f"{_CAT_CODE[category]}-{_FINISH_CODE[finish]}-{idx:03d}"
                name = f"{collection} {finish.title()} {category.title()}"
                products.append(
                    Product(
                        sku=sku,
                        name=name,
                        collection=collection,
                        category=category,
                        finish=finish,
                        material=material,
                        price=price,
                        styles=styles,
                        rooms=rooms_pick,
                    )
                )
    return products


def main(seed: int = DEFAULT_SEED, embedder_pref: str | None = None) -> None:
    products = build_products(seed)
    embedder = get_embedder(embedder_pref or os.getenv("RAG_EMBEDDER", "auto"))
    vectors = embedder.encode([p.document() for p in products])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "seed": seed,
            "count": len(products),
            "embed_dim": int(vectors.shape[1]),
            "embed_backend": embedder.backend,
            "schema_version": 1,
        },
        "items": [p.__dict__ for p in products],
    }
    CATALOG_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True))
    np.savez_compressed(EMBEDDINGS_NPZ, vectors=vectors.astype(np.float32))

    print(
        f"Built {len(products)} products (seed={seed}) -> {CATALOG_JSON.name}, "
        f"embeddings {vectors.shape} via {embedder.backend} -> {EMBEDDINGS_NPZ.name}"
    )


if __name__ == "__main__":
    main()
