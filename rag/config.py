"""Phase 0: Central configuration for the RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "100"))

PARENT_CHUNK_SIZE: int = int(os.getenv("PARENT_CHUNK_SIZE", "2000"))
PARENT_CHUNK_OVERLAP: int = int(os.getenv("PARENT_CHUNK_OVERLAP", "200"))
CHILD_CHUNK_SIZE: int = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
CHILD_CHUNK_OVERLAP: int = int(os.getenv("CHILD_CHUNK_OVERLAP", "50"))

FAISS_INDEX_DIR: Path = Path(os.getenv("FAISS_INDEX_DIR", "faiss_index"))
FAISS_INDEX_FILE: Path = FAISS_INDEX_DIR / "index.faiss"
FAISS_META_FILE: Path = FAISS_INDEX_DIR / "metadata.pkl"

RETRIEVAL_CHILD_K: int = int(os.getenv("RETRIEVAL_CHILD_K", "6"))
RETRIEVAL_PARENT_K: int = int(os.getenv("RETRIEVAL_PARENT_K", "4"))
RETRIEVAL_SCORE_THRESHOLD: float = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "1.5"))

MAX_DOC_CHARS: int = int(os.getenv("MAX_DOC_CHARS", "500_000"))
SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf", ".docx", ".doc", ".txt", ".md", ".rst", ".csv"
)
