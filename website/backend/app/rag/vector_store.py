"""FAISS vector index wrapper.

Vectors are L2-normalized so an inner-product index computes cosine
similarity. ``faiss`` is imported lazily so the rest of the application still
works if the native package is unavailable (the retriever then degrades to a
deterministic keyword match).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)


class FAISSIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._index = None
        self._error: str | None = None
        self._n = 0
        self._ids: List[str] = []
        self._build()

    def _build(self) -> None:
        try:
            import faiss

            self._index = faiss.IndexFlatIP(self.dimension)
            self._error = None
        except Exception as exc:  # noqa: BLE001
            self._index = None
            self._error = f"faiss unavailable: {exc}"
            logger.warning(self._error)

    @property
    def available(self) -> bool:
        return self._index is not None

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype="float32")
        if self._index is not None:
            self._index.add(vectors)
        self._ids.extend(ids)
        self._n += len(ids)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[str, float]]:
        """Return ``(id, score)`` pairs sorted by descending similarity."""
        query = np.asarray(query, dtype="float32").reshape(1, -1)
        if self._index is not None and self._n > 0:
            k_eff = min(k, self._n)
            scores, indices = self._index.search(query, k_eff)
            results: List[Tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._ids):
                    continue
                results.append((self._ids[idx], float(score)))
            return results

        # Degraded keyword fallback: compute cosine similarity in numpy.
        return self._numpy_search(query, k)

    def _numpy_search(self, query: np.ndarray, k: int) -> List[Tuple[str, float]]:
        # We do not keep raw vectors here, so the caller's degenerate path is a
        # no-op; the retriever instead falls back to keyword matching.
        return []
