"""Phase 3: Gemini Embeddings."""

from __future__ import annotations

import logging
import os
from typing import Optional

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag.config import EMBED_BATCH_SIZE, GEMINI_API_KEY, GEMINI_EMBED_MODEL

logger = logging.getLogger(__name__)

_doc_embedder: Optional[GoogleGenerativeAIEmbeddings] = None
_query_embedder: Optional[GoogleGenerativeAIEmbeddings] = None


def _build_embedder(task_type: str) -> GoogleGenerativeAIEmbeddings:
    api_key = GEMINI_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file."
        )

    use_vertexai = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    kwargs: dict = {
        "model": GEMINI_EMBED_MODEL,
        "google_api_key": api_key,
        "task_type": task_type,
    }
    if use_vertexai:
        kwargs["vertexai"] = True

    return GoogleGenerativeAIEmbeddings(**kwargs)


def _get_doc_embedder() -> GoogleGenerativeAIEmbeddings:
    global _doc_embedder
    if _doc_embedder is None:
        _doc_embedder = _build_embedder("RETRIEVAL_DOCUMENT")
        logger.info(
            "[Embedder] Document embedder initialised (%s, vertexai=%s).",
            GEMINI_EMBED_MODEL,
            _doc_embedder._use_vertexai,
        )
    return _doc_embedder


def _get_query_embedder() -> GoogleGenerativeAIEmbeddings:
    global _query_embedder
    if _query_embedder is None:
        _query_embedder = _build_embedder("RETRIEVAL_QUERY")
        logger.info(
            "[Embedder] Query embedder initialised (%s, vertexai=%s).",
            GEMINI_EMBED_MODEL,
            _query_embedder._use_vertexai,
        )
    return _query_embedder


def get_doc_embedder() -> GoogleGenerativeAIEmbeddings:
    """Return the document-indexing embeddings model."""
    return _get_doc_embedder()


def get_query_embedder() -> GoogleGenerativeAIEmbeddings:
    """Return the query embeddings model."""
    return _get_query_embedder()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of document texts in batches."""
    if not texts:
        return []

    embedder = _get_doc_embedder()
    all_vectors: list[list[float]] = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        vectors = embedder.embed_documents(batch)
        all_vectors.extend(vectors)

    logger.info("[Embedder] Embedded %d text(s) → %d vector(s).", len(texts), len(all_vectors))
    return all_vectors


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    embedder = _get_query_embedder()
    vector = embedder.embed_query(query)
    logger.debug("[Embedder] Query embedded (%d dims).", len(vector))
    return vector
