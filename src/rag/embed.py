"""Local text embeddings — no network at query time, no API.

Two backends, same interface (`Embedder.encode(list[str]) -> np.ndarray`,
L2-normalized rows so cosine similarity == dot product):

1. **sentence-transformers** (`all-MiniLM-L6-v2`, 384-d) when the optional
   ``[st]`` extra is installed. This is the real semantic backend.
2. **HashingEmbedder** — a deterministic char/word n-gram hashing vectorizer
   used as a fallback when sentence-transformers is unavailable (CI, offline,
   minimal installs). It is fully local and seed-stable, so retrieval and all
   tests behave identically run to run; semantics are weaker than a transformer
   but good enough for the demo's lexical+fuzzy matching.

Both backends are deterministic given the same inputs, which keeps the catalog
build reproducible (a non-negotiable for this project).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

# Keep dims identical across backends so a catalog built with one backend has
# the same on-disk shape as another (only values differ).
EMBED_DIM = 384
ST_MODEL_NAME = "all-MiniLM-L6-v2"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


@dataclass
class HashingEmbedder:
    """Deterministic, dependency-free fallback embedder.

    Hashes word unigrams/bigrams and character 3-grams into a fixed-width vector
    (the "hashing trick"), with a signed hash to reduce collisions, then L2
    normalizes. Purely lexical, but stable and offline.
    """

    dim: int = EMBED_DIM
    backend: str = "hashing"

    def _features(self, text: str) -> list[str]:
        toks = _TOKEN_RE.findall(text.lower())
        feats: list[str] = list(toks)
        feats += [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]  # word bigrams
        joined = " ".join(toks)
        feats += [joined[i : i + 3] for i in range(max(0, len(joined) - 2))]  # char 3-grams
        return feats

    def _hash(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "big") % self.dim
        sign = 1.0 if (h[4] & 1) else -1.0
        return idx, sign

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                idx, sign = self._hash(feat)
                out[row, idx] += sign
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Wrapper around sentence-transformers (lazy import)."""

    backend = "sentence-transformers"

    def __init__(self, model_name: str = ST_MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # heavy, optional

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vecs.astype(np.float32)


def get_embedder(prefer: str = "auto") -> HashingEmbedder | SentenceTransformerEmbedder:
    """Return the best available embedder.

    ``prefer="auto"`` uses sentence-transformers if importable, else the hashing
    fallback. ``prefer="hashing"`` forces the deterministic fallback (used by
    tests so they never depend on a model download).
    """
    if prefer == "hashing":
        return HashingEmbedder()
    if prefer in ("auto", "st"):
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            if prefer == "st":
                raise
            return HashingEmbedder()
    raise ValueError(f"unknown embedder preference: {prefer!r}")
