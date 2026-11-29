"""Phase 2: Parent-Child Chunking."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import (
    CHILD_CHUNK_OVERLAP,
    CHILD_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)
from rag.loader import LoadedDocument

logger = logging.getLogger(__name__)

_PARENT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=PARENT_CHUNK_SIZE,
    chunk_overlap=PARENT_CHUNK_OVERLAP,
    separators=["\n\n\n", "\n\n", "\n", ". ", "! ", "? ", " ", ""],
    length_function=len,
)

_CHILD_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHILD_CHUNK_SIZE,
    chunk_overlap=CHILD_CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    length_function=len,
)


@dataclass
class ChunkResult:
    """Parent-child chunking output ready for indexing."""

    parents: dict[str, Document] = field(default_factory=dict)
    children: list[Document] = field(default_factory=list)
    source_label: str = ""
    parent_count: int = 0
    child_count: int = 0


def _chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _parent_id(source_label: str, parent_index: int, text: str) -> str:
    raw = f"{source_label}::parent::{parent_index}::{_chunk_hash(text)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _child_id(parent_id: str, child_index: int, text: str) -> str:
    raw = f"{parent_id}::child::{child_index}::{_chunk_hash(text)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk(loaded_doc: LoadedDocument) -> ChunkResult:
    """Split a LoadedDocument into parent chunks and child chunks."""
    result = ChunkResult(source_label=loaded_doc.source_label)
    source = loaded_doc.source_label

    parent_docs = _PARENT_SPLITTER.split_documents([loaded_doc.document])
    logger.info("[Chunker] '%s' → %d parent chunk(s).", source, len(parent_docs))

    for p_idx, parent_doc in enumerate(parent_docs):
        p_id = _parent_id(source, p_idx, parent_doc.page_content)
        parent_doc.metadata.update(
            {
                "parent_id": p_id,
                "parent_index": p_idx,
                "source": source,
                "chunk_type": "parent",
            }
        )
        result.parents[p_id] = parent_doc

        child_docs = _CHILD_SPLITTER.split_documents([parent_doc])
        for c_idx, child_doc in enumerate(child_docs):
            c_id = _child_id(p_id, c_idx, child_doc.page_content)
            child_doc.metadata.update(
                {
                    "child_id": c_id,
                    "child_index": c_idx,
                    "parent_id": p_id,
                    "parent_index": p_idx,
                    "source": source,
                    "chunk_type": "child",
                }
            )
            result.children.append(child_doc)

    result.parent_count = len(result.parents)
    result.child_count = len(result.children)

    logger.info(
        "[Chunker] '%s' → %d parent(s), %d child chunk(s).",
        source,
        result.parent_count,
        result.child_count,
    )
    return result
