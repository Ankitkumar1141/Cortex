"""Phase 5: Parent-Child Retrieval."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_core.documents import Document

from rag.config import (
    RETRIEVAL_CHILD_K,
    RETRIEVAL_PARENT_K,
    RETRIEVAL_SCORE_THRESHOLD,
)
from rag.store import child_count, get_faiss_vs, get_parent_store

logger = logging.getLogger(__name__)


@dataclass
class RetrievedResult:
    """A single parent-chunk result returned to the RAG node."""

    parent_doc: Document
    source: str
    parent_id: str
    best_score: float = 0.0
    child_hits: int = 1

    def to_context_block(self) -> str:
        """Format for injection into an LLM prompt."""
        return (
            f"[Source: {self.source} | parent_id: {self.parent_id[:8]}… "
            f"| relevance_score: {self.best_score:.3f}]\n"
            f"{self.parent_doc.page_content.strip()}"
        )


def retrieve(query: str, child_k: int = RETRIEVAL_CHILD_K) -> list[RetrievedResult]:
    """Retrieve the most relevant parent chunks for a query."""
    vs = get_faiss_vs()
    if vs is None or child_count() == 0:
        logger.info("[Retriever] Index is empty — no results.")
        return []

    effective_k = min(child_k, child_count())
    try:
        child_hits = vs.similarity_search_with_score(query, k=effective_k)
    except Exception as exc:
        logger.error("[Retriever] FAISS search failed: %s", exc)
        return []

    child_hits = [
        (doc, score) for doc, score in child_hits if score <= RETRIEVAL_SCORE_THRESHOLD
    ]
    if not child_hits:
        return []

    parent_store = get_parent_store()
    parent_hits: dict[str, dict] = {}

    for doc, score in child_hits:
        pid = doc.metadata.get("parent_id")
        if not pid or pid not in parent_store:
            continue

        if pid not in parent_hits:
            parent_hits[pid] = {
                "best_score": score,
                "child_hits": 1,
                "source": doc.metadata.get("source", "unknown"),
            }
        else:
            existing = parent_hits[pid]
            existing["child_hits"] += 1
            if score < existing["best_score"]:
                existing["best_score"] = score

    if not parent_hits:
        return []

    ranked = sorted(parent_hits.items(), key=lambda x: x[1]["best_score"])[
        :RETRIEVAL_PARENT_K
    ]

    results = [
        RetrievedResult(
            parent_doc=parent_store[pid],
            source=info["source"],
            parent_id=pid,
            best_score=info["best_score"],
            child_hits=info["child_hits"],
        )
        for pid, info in ranked
    ]

    logger.info(
        "[Retriever] Query returned %d parent chunk(s) from %d child hit(s).",
        len(results),
        len(child_hits),
    )
    return results
