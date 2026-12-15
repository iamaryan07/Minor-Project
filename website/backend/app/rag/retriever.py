"""Retrieval and correction proposal for the self-healing agent.

The retriever embeds the curated knowledge base, indexes it with FAISS, and —
given a failure — retrieves the most relevant context and proposes a *safe*
correction by selecting from the predefined fix registry (see
``app.agents.operations``).

The LLM may refine the selection when available; otherwise the retriever picks
deterministically. In all cases the proposal is constrained to the registry and
validated before the self-healing agent applies it.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.agents.operations import fix_by_id, fixes_for_category
from app.core.config import Settings
from app.core.logging import get_logger
from app.rag.embeddings import Embedder
from app.rag.knowledge_base import KNOWLEDGE_BASE, entry_text
from app.rag.vector_store import FAISSIndex
from app.services.llm import LLMClient

logger = get_logger(__name__)


@dataclass
class RetrievalContext:
    entries: List[Dict[str, Any]] = field(default_factory=list)
    backend: str = "unavailable"
    available: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entries": self.entries,
            "backend": self.backend,
            "available": self.available,
        }


@dataclass
class CorrectionProposal:
    fix_id: Optional[str] = None
    fix_label: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    llm_used: bool = False
    llm_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fix_id": self.fix_id,
            "fix_label": self.fix_label,
            "params": self.params,
            "reasoning": self.reasoning,
            "llm_used": self.llm_used,
            "llm_error": self.llm_error,
        }


class Retriever:
    def __init__(self, settings: Settings, llm_client: LLMClient) -> None:
        self.settings = settings
        self.llm = llm_client
        self._embedder = Embedder(settings)
        self._index: Optional[FAISSIndex] = None
        self._ids: List[str] = []
        self._built = False
        self._lock = threading.Lock()

    # -- index --------------------------------------------------------------

    def build(self) -> Dict[str, Any]:
        with self._lock:
            if self._built:
                return self.status()
            corpus = [entry_text(entry) for entry in KNOWLEDGE_BASE]
            self._ids = [entry["id"] for entry in KNOWLEDGE_BASE]
            try:
                self._embedder.fit(corpus)
                vectors = self._embedder.corpus_vectors()
                self._index = FAISSIndex(self._embedder.dim)
                self._index.add(self._ids, vectors)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to build retrieval index: %s", exc)
                self._index = FAISSIndex(1)  # degraded
            self._built = True
            return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "built": self._built,
            "embedding": self._embedder.status(),
            "faiss_available": bool(self._index and self._index.available),
            "knowledge_entries": len(KNOWLEDGE_BASE),
        }

    # -- retrieval ----------------------------------------------------------

    def retrieve(self, query: str, k: Optional[int] = None) -> RetrievalContext:
        self.build()
        top_k = k or self.settings.rag_top_k
        if not self._built or not self._index or not self._index.available:
            return self._keyword_fallback(query, top_k)

        query_vec = self._embedder.embed([query])
        hits = self._index.search(query_vec, top_k)
        if not hits:
            return self._keyword_fallback(query, top_k)

        entries: List[Dict[str, Any]] = []
        for entry_id, score in hits:
            entry = next((e for e in KNOWLEDGE_BASE if e["id"] == entry_id), None)
            if entry:
                entries.append(
                    {
                        "id": entry["id"],
                        "title": entry["title"],
                        "category": entry["category"],
                        "remedy": entry["remedy"],
                        "similarity": round(float(score), 4),
                    }
                )
        backend = f"faiss+{self._embedder.mode}"
        return RetrievalContext(entries=entries, backend=backend, available=True)

    def _keyword_fallback(self, query: str, k: int) -> RetrievalContext:
        """Deterministic keyword match when FAISS/embeddings are unavailable."""
        terms = set(query.lower().split())
        scored = []
        for entry in KNOWLEDGE_BASE:
            haystack = entry_text(entry).lower()
            overlap = len(terms & set(haystack.split()))
            # Bonus for category mention.
            if entry["category"] in query.lower():
                overlap += 2
            if overlap:
                scored.append((overlap, entry))
        scored.sort(key=lambda item: item[0], reverse=True)
        entries = [
            {
                "id": e["id"],
                "title": e["title"],
                "category": e["category"],
                "remedy": e["remedy"],
                "similarity": float(score) / 10.0,
            }
            for score, e in scored[:k]
        ]
        return RetrievalContext(
            entries=entries,
            backend="keyword-fallback",
            available=bool(entries),
        )

    # -- correction proposal ------------------------------------------------

    def propose_correction(
        self,
        error_text: str,
        category: str,
        context: RetrievalContext,
        max_tokens: int = 400,
    ) -> CorrectionProposal:
        """Propose a safe correction from the fixed registry."""
        candidates = fixes_for_category(category)

        # 1) Try the LLM (only refines which registry fix to apply).
        if self.llm.configured:
            llm_proposal = self._llm_propose(error_text, category, context, candidates, max_tokens)
            if llm_proposal is not None:
                return llm_proposal

        # 2) Deterministic selection from retrieved context.
        for entry in context.entries:
            fix_id = entry.get("id")
            fix = fix_by_id(fix_id) if fix_id else None
            if fix is None and entry.get("fix_id"):
                fix = fix_by_id(entry["fix_id"])
            if fix and fix.category == category:
                return CorrectionProposal(
                    fix_id=fix.id,
                    fix_label=fix.label,
                    params=dict(fix.params),
                    reasoning=(
                        f"Deterministic selection from retrieved context "
                        f"'{entry['title']}': {entry['remedy']}"
                    ),
                    llm_used=False,
                )

        # 3) Fall back to the first candidate for the category, if any.
        if candidates:
            fix = candidates[0]
            return CorrectionProposal(
                fix_id=fix.id,
                fix_label=fix.label,
                params=dict(fix.params),
                reasoning=(
                    f"Deterministic selection: '{fix.label}' is the default "
                    f"remedy for category '{category}'."
                ),
                llm_used=False,
            )

        # No predefined fix exists for this category — report and skip.
        return CorrectionProposal(
            fix_id=None,
            reasoning=(
                f"No predefined operation applies to category '{category}'. "
                f"The failure will be recorded as a limitation."
            ),
            llm_used=False,
        )

    def _llm_propose(
        self,
        error_text: str,
        category: str,
        context: RetrievalContext,
        candidates,
        max_tokens: int,
    ) -> Optional[CorrectionProposal]:
        registry = [
            {
                "id": f.id,
                "label": f.label,
                "category": f.category,
                "description": f.description,
                "params": f.params,
            }
            for f in candidates
        ]
        retrieved = context.entries[: self.settings.rag_top_k]
        prompt = (
            "You are the correction module of a self-healing data analysis agent. "
            "Select the single most appropriate predefined fix from the registry "
            "for the failure below. You may ONLY choose a fix id from the registry. "
            "Respond with strict JSON: {\"fix_id\": \"...\", \"reasoning\": \"...\"}.\n\n"
            f"Failure category: {category}\n"
            f"Failure details: {error_text[:800]}\n\n"
            f"Retrieved context:\n{json.dumps(retrieved, ensure_ascii=False)}\n\n"
            f"Fix registry:\n{json.dumps(registry, ensure_ascii=False)}\n\n"
            "If no fix applies, respond with {\"fix_id\": null, \"reasoning\": \"...\"}."
        )
        result = self.llm.generate_json(
            prompt,
            system="You select predefined, safe data-cleaning fixes. Never invent code.",
            max_tokens=max_tokens,
        )
        if not result.used:
            return None

        try:
            data = json.loads(result.text or "{}")
        except json.JSONDecodeError:
            return None

        fix_id = data.get("fix_id")
        reasoning = str(data.get("reasoning", "")).strip()
        if fix_id is None or fix_id == "null":
            return CorrectionProposal(
                fix_id=None,
                reasoning=reasoning or "LLM determined no fix applies.",
                llm_used=True,
            )

        fix = fix_by_id(str(fix_id))
        if fix is None or fix.category != category:
            # Reject invalid/out-of-category selection and fall back.
            return None

        return CorrectionProposal(
            fix_id=fix.id,
            fix_label=fix.label,
            params=dict(fix.params),
            reasoning=reasoning or f"LLM selected '{fix.label}'.",
            llm_used=True,
        )
