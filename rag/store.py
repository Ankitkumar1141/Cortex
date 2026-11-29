"""Phase 4: FAISS Vector Store and Parent Side-Store."""

from __future__ import annotations

import logging
import pickle
import threading
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag.chunker import ChunkResult
from rag.config import FAISS_INDEX_DIR, FAISS_INDEX_FILE, FAISS_META_FILE
from rag.embedder import get_doc_embedder

logger = logging.getLogger(__name__)

_lock = threading.Lock()

_faiss_vs: Optional[FAISS] = None
_parent_store: dict[str, Document] = {}
_child_meta: list[dict] = []
_child_ids: set[str] = set()
_source_registry: dict[str, int] = {}


def _ensure_dir() -> None:
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)


def _save() -> None:
    if _faiss_vs is None:
        return
    _ensure_dir()
    _faiss_vs.save_local(str(FAISS_INDEX_DIR))
    with open(FAISS_META_FILE, "wb") as f:
        pickle.dump(
            {
                "parent_store": _parent_store,
                "child_meta": _child_meta,
                "child_ids": _child_ids,
                "source_registry": _source_registry,
            },
            f,
        )
    logger.debug("[Store] Saved FAISS index + metadata to '%s'.", FAISS_INDEX_DIR)


def _load() -> None:
    global _faiss_vs, _parent_store, _child_meta, _child_ids, _source_registry
    if not FAISS_INDEX_FILE.exists() or not FAISS_META_FILE.exists():
        logger.info("[Store] No existing index found — starting fresh.")
        return
    try:
        embedder = get_doc_embedder()
        _faiss_vs = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embedder,
            allow_dangerous_deserialization=True,
        )
        with open(FAISS_META_FILE, "rb") as f:
            meta = pickle.load(f)
        _parent_store = meta.get("parent_store", {})
        _child_meta = meta.get("child_meta", [])
        _child_ids = meta.get("child_ids", set())
        _source_registry = meta.get("source_registry", {})
        logger.info(
            "[Store] Loaded index — %d child chunk(s), %d parent(s), %d source(s).",
            len(_child_ids),
            len(_parent_store),
            len(_source_registry),
        )
    except Exception as exc:
        logger.error("[Store] Failed to load index (%s); starting fresh.", exc)
        _faiss_vs = None
        _parent_store = {}
        _child_meta = []
        _child_ids = set()
        _source_registry = {}


_load()


def get_faiss_vs() -> Optional[FAISS]:
    """Return the current FAISS vectorstore (None if empty)."""
    return _faiss_vs


def get_parent_store() -> dict[str, Document]:
    """Return the parent side-store."""
    return _parent_store


def child_count() -> int:
    """Return the total number of indexed child chunks."""
    return len(_child_ids)


def add_chunks(chunk_result: ChunkResult) -> int:
    """Index a ChunkResult into FAISS and the parent store, skipping duplicates."""
    global _faiss_vs

    new_children = [
        doc
        for doc in chunk_result.children
        if doc.metadata["child_id"] not in _child_ids
    ]

    if not new_children:
        logger.info(
            "[Store] Source '%s' — all chunks already indexed (skipped).",
            chunk_result.source_label,
        )
        return 0

    with _lock:
        embedder = get_doc_embedder()
        texts = [doc.page_content for doc in new_children]
        metadatas = [doc.metadata for doc in new_children]

        if _faiss_vs is None:
            _faiss_vs = FAISS.from_texts(
                texts=texts,
                embedding=embedder,
                metadatas=metadatas,
            )
        else:
            _faiss_vs.add_texts(texts=texts, metadatas=metadatas)

        for doc in new_children:
            _child_ids.add(doc.metadata["child_id"])
            _child_meta.append(doc.metadata)

        for pid, parent_doc in chunk_result.parents.items():
            _parent_store[pid] = parent_doc

        source = chunk_result.source_label
        _source_registry[source] = _source_registry.get(source, 0) + len(new_children)

        _save()

    logger.info(
        "[Store] Added %d new child chunk(s) for source '%s'.",
        len(new_children),
        chunk_result.source_label,
    )
    return len(new_children)


def list_sources() -> list[dict]:
    """Return all ingested sources with their child chunk counts."""
    return [
        {"source": s, "chunk_count": c}
        for s, c in sorted(_source_registry.items())
    ]


def delete_source(source_label: str) -> int:
    """Remove all child and parent chunks for a given source."""
    global _faiss_vs

    if source_label not in _source_registry:
        logger.info("[Store] Source '%s' not found in registry.", source_label)
        return 0

    with _lock:
        ids_to_remove = {
            m["child_id"] for m in _child_meta if m.get("source") == source_label
        }
        parent_ids_to_remove = {
            m["parent_id"] for m in _child_meta if m.get("source") == source_label
        }

        if not ids_to_remove:
            return 0

        if _faiss_vs is not None:
            faiss_ids_to_delete = [
                fid
                for fid, did in _faiss_vs.index_to_docstore_id.items()
                if _faiss_vs.docstore.search(did) is not None
                and _faiss_vs.docstore.search(did).metadata.get("child_id")
                in ids_to_remove
            ]
            if faiss_ids_to_delete:
                _faiss_vs.delete([str(i) for i in faiss_ids_to_delete])

        for pid in parent_ids_to_remove:
            _parent_store.pop(pid, None)

        _child_meta[:] = [m for m in _child_meta if m.get("source") != source_label]
        _child_ids.difference_update(ids_to_remove)
        _source_registry.pop(source_label, None)

        if not _child_ids:
            _faiss_vs = None

        _save()

    logger.info(
        "[Store] Deleted %d child chunk(s) for source '%s'.",
        len(ids_to_remove),
        source_label,
    )
    return len(ids_to_remove)


def clear_all() -> None:
    """Wipe the entire FAISS index and all stored data."""
    global _faiss_vs, _parent_store, _child_meta, _child_ids, _source_registry
    with _lock:
        _faiss_vs = None
        _parent_store = {}
        _child_meta = []
        _child_ids = set()
        _source_registry = {}
        for f in [FAISS_INDEX_FILE, FAISS_META_FILE, FAISS_INDEX_DIR / "index.pkl"]:
            try:
                Path(f).unlink(missing_ok=True)
            except Exception:
                pass
    logger.info("[Store] Index cleared.")
