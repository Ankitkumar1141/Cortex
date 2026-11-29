"""Phase 1: Document Loading using LangChain document loaders."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from rag.config import MAX_DOC_CHARS, SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class LoadedDocument:
    """Container returned by loader functions."""

    document: Document
    source_label: str
    char_count: int


_LOADER_MAP = {
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".docx": lambda p: Docx2txtLoader(str(p)),
    ".doc": lambda p: Docx2txtLoader(str(p)),
    ".csv": lambda p: CSVLoader(str(p), encoding="utf-8"),
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    ".md": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    ".rst": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
}


def load_file(path: str | Path, source_label: str = "") -> LoadedDocument:
    """Load a local file using the appropriate LangChain document loader."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    label = source_label or path.name
    logger.info("[Loader] Loading '%s' as '%s' …", path.name, label)

    loader_factory = _LOADER_MAP.get(
        suffix,
        lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    )
    docs = loader_factory(path).load()

    raw_text = "\n\n".join(doc.page_content for doc in docs if doc.page_content.strip())
    if len(raw_text) > MAX_DOC_CHARS:
        logger.warning(
            "[Loader] '%s' exceeds MAX_DOC_CHARS (%d); truncating.",
            path.name,
            MAX_DOC_CHARS,
        )
        raw_text = raw_text[:MAX_DOC_CHARS]

    if not raw_text.strip():
        raise ValueError(f"File '{path.name}' produced no extractable text.")

    document = Document(
        page_content=raw_text,
        metadata={
            "source": label,
            "file_name": path.name,
            "file_extension": suffix,
            "char_count": len(raw_text),
        },
    )

    logger.info("[Loader] '%s' loaded — %d characters.", label, len(raw_text))
    return LoadedDocument(
        document=document,
        source_label=label,
        char_count=len(raw_text),
    )


def load_text(text: str, source_label: str) -> LoadedDocument:
    """Wrap a raw text string into a LoadedDocument."""
    if not text.strip():
        raise ValueError("Cannot load an empty text string.")

    if len(text) > MAX_DOC_CHARS:
        logger.warning(
            "[Loader] Text for '%s' exceeds MAX_DOC_CHARS; truncating.", source_label
        )
        text = text[:MAX_DOC_CHARS]

    document = Document(
        page_content=text,
        metadata={
            "source": source_label,
            "file_name": "<pasted text>",
            "file_extension": ".txt",
            "char_count": len(text),
        },
    )
    logger.info("[Loader] Text '%s' loaded — %d characters.", source_label, len(text))
    return LoadedDocument(
        document=document,
        source_label=source_label,
        char_count=len(text),
    )
