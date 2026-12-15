"""Embedding provider with a deterministic fallback.

Primary backend
    sentence-transformers/all-MiniLM-L6-v2 (384-dim dense vectors).

Fallback backend
    A deterministic TF-IDF vectorizer fitted on the knowledge base. It requires
    no network and no model download, so self-healing retrieval keeps working
    offline, in CI, and when the embedding model is unavailable.

Both backends L2-normalize vectors so the FAISS inner-product index computes
cosine similarity.
"""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

MODE_AUTO = "auto"
MODE_SENTENCE = "sentence-transformers"
MODE_TFIDF = "tfidf"


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._mode: Optional[str] = None
        self._model = None
        self._tfidf = None
        self._dim: int = 0
        self._error: Optional[str] = None
        self._lock = threading.Lock()

    # -- status -------------------------------------------------------------

    @property
    def mode(self) -> Optional[str]:
        return self._mode

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def error(self) -> Optional[str]:
        return self._error

    def status(self) -> dict:
        return {"mode": self._mode, "dim": self._dim, "error": self._error}

    # -- fitting (knowledge base) -------------------------------------------

    def fit(self, corpus: List[str]) -> None:
        """Index the knowledge-base corpus using the selected backend."""
        with self._lock:
            if self._mode is not None:
                return
            requested = (self.settings.embedding_mode or MODE_AUTO).strip().lower()
            if requested in (MODE_SENTENCE, MODE_AUTO):
                if self._try_sentence_transformer(corpus):
                    self._mode = MODE_SENTENCE
                    return
            if requested == MODE_SENTENCE and self._mode is None:
                # Explicitly requested the sentence backend and it failed.
                self._error = self._error or "sentence-transformers unavailable"
                raise RuntimeError(self._error)
            # Fall back to TF-IDF.
            self._try_tfidf(corpus)
            self._mode = MODE_TFIDF

    def _try_sentence_transformer(self, corpus: List[str]) -> bool:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.settings.embedding_model)
            vectors = model.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
            vectors = np.asarray(vectors, dtype="float32")
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            self._model = model
            self._dim = int(vectors.shape[1])
            self._cached_vectors = vectors
            logger.info("Embedder ready via sentence-transformers (dim=%d)", self._dim)
            return True
        except Exception as exc:  # noqa: BLE001
            self._error = f"sentence-transformers unavailable: {exc}"
            logger.warning(self._error)
            return False

    def _try_tfidf(self, corpus: List[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(lowercase=True, norm="l2", sublinear_tf=True)
        vectors = vectorizer.fit_transform(corpus).toarray().astype("float32")
        self._tfidf = vectorizer
        self._dim = int(vectors.shape[1])
        self._cached_vectors = vectors
        logger.info("Embedder ready via TF-IDF fallback (dim=%d)", self._dim)

    # -- embedding ----------------------------------------------------------

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of texts, L2-normalized, as float32 (n, dim)."""
        with self._lock:
            if self._mode is None:
                # Fit lazily on an empty fallback corpus — used only when embed()
                # is called before fit(); a tiny vocabulary still yields a
                # usable (if weak) deterministic vector.
                self.fit(["missing values duplicate rows numeric datetime forecast"])

        if self._mode == MODE_SENTENCE:
            vectors = np.asarray(
                self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                dtype="float32",
            )
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            return vectors

        # TF-IDF fallback: transform (OOV words are simply ignored).
        vectors = self._tfidf.transform(texts).toarray().astype("float32")
        return self._normalize(vectors)

    def corpus_vectors(self) -> np.ndarray:
        return np.asarray(self._cached_vectors, dtype="float32")

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype("float32")
