"""Phase 6: Ingestion Orchestrator."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from rag.chunker import chunk
from rag.loader import load_file, load_text
from rag.store import add_chunks

logger = logging.getLogger(__name__)


def ingest_file(path: str | Path, source_label: str = "") -> int:
    """Load a file, chunk it, and store embeddings in FAISS."""
    loaded = load_file(path, source_label=source_label)
    chunks = chunk(loaded)
    added = add_chunks(chunks)
    logger.info(
        "[Ingestor] '%s' — %d parent(s), %d child(ren), %d new chunk(s) added.",
        loaded.source_label,
        chunks.parent_count,
        chunks.child_count,
        added,
    )
    return added


def ingest_text(text: str, source_label: str) -> int:
    """Wrap raw text, chunk it, and store embeddings in FAISS."""
    loaded = load_text(text, source_label=source_label)
    chunks = chunk(loaded)
    added = add_chunks(chunks)
    logger.info(
        "[Ingestor] Text '%s' — %d parent(s), %d child(ren), %d new chunk(s) added.",
        source_label,
        chunks.parent_count,
        chunks.child_count,
        added,
    )
    return added


def ingest_uploaded_bytes(
    file_bytes: bytes, file_name: str, source_label: str = ""
) -> int:
    """Ingest uploaded file bytes via a temporary file."""
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        return ingest_file(tmp_path, source_label=source_label or file_name)
    finally:
        tmp_path.unlink(missing_ok=True)
