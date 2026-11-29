"""Public API surface for the RAG package."""

from rag.ingestor import ingest_file, ingest_text, ingest_uploaded_bytes
from rag.retriever import RetrievedResult, retrieve
from rag.store import child_count, clear_all, delete_source, list_sources

__all__ = [
    "RAGPipeline",
    "IngestReport",
    "ingest_file",
    "ingest_text",
    "ingest_uploaded_bytes",
    "retrieve",
    "RetrievedResult",
    "list_sources",
    "delete_source",
    "clear_all",
    "child_count",
]


def __getattr__(name: str):
    if name in ("RAGPipeline", "IngestReport"):
        from rag import rag_pipeline

        return getattr(rag_pipeline, name)
    raise AttributeError(f"module 'rag' has no attribute {name!r}")
