"""Automated end-to-end RAG pipeline orchestrator."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

from rag.chunker import chunk
from rag.config import RETRIEVAL_CHILD_K, SUPPORTED_EXTENSIONS
from rag.ingestor import ingest_file, ingest_text, ingest_uploaded_bytes
from rag.loader import load_file
from rag.retriever import RetrievedResult, retrieve
from rag.store import (
    add_chunks,
    child_count,
    clear_all,
    delete_source,
    get_parent_store,
    list_sources,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    """Summary of a batch or directory ingestion run."""

    files_processed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks_added: int = 0
    errors: dict[str, str] = field(default_factory=dict)


class RAGPipeline:
    """High-level interface automating ingestion, indexing, retrieval, and management."""

    def ingest_file(self, path: str | Path, source_label: str = "") -> int:
        """Ingest a single file and return the number of new child chunks added."""
        return ingest_file(path, source_label=source_label)

    def ingest_text(self, text: str, source_label: str) -> int:
        """Ingest a raw text string and return the number of new child chunks added."""
        return ingest_text(text, source_label=source_label)

    def ingest_bytes(
        self, file_bytes: bytes, file_name: str, source_label: str = ""
    ) -> int:
        """Ingest file bytes and return the number of new child chunks added."""
        return ingest_uploaded_bytes(
            file_bytes=file_bytes,
            file_name=file_name,
            source_label=source_label,
        )

    def ingest_directory(
        self,
        directory: str | Path,
        recursive: bool = True,
        extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS,
    ) -> IngestReport:
        """Scan a directory and ingest all supported documents."""
        root = Path(directory)
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")

        pattern = "**/*" if recursive else "*"
        candidates = sorted(
            p
            for p in root.glob(pattern)
            if p.is_file() and p.suffix.lower() in extensions
        )

        report = IngestReport()
        for file_path in candidates:
            label = str(file_path.relative_to(root))
            try:
                loaded = load_file(file_path, source_label=label)
                chunks = chunk(loaded)
                added = add_chunks(chunks)
                report.files_processed += 1
                report.chunks_added += added
                if added == 0:
                    report.files_skipped += 1
            except Exception as exc:
                logger.error("[Pipeline] Failed to ingest '%s': %s", file_path, exc)
                report.files_failed += 1
                report.errors[str(file_path)] = str(exc)

        logger.info(
            "[Pipeline] Directory '%s': %d processed, %d skipped, %d failed, %d chunks added.",
            root,
            report.files_processed,
            report.files_skipped,
            report.files_failed,
            report.chunks_added,
        )
        return report

    def query(
        self, question: str, child_k: int = RETRIEVAL_CHILD_K
    ) -> list[RetrievedResult]:
        """Retrieve relevant parent chunks for a question."""
        return retrieve(question, child_k=child_k)

    def format_context(
        self, question: str, child_k: int = RETRIEVAL_CHILD_K
    ) -> tuple[str, list[str]]:
        """Retrieve parent chunks and return (formatted_context, sorted_sources)."""
        results = self.query(question, child_k=child_k)
        if not results:
            return "", []
        context = "\n\n".join(r.to_context_block() for r in results)
        sources = sorted({r.source for r in results})
        return context, sources

    def list_sources(self) -> list[dict]:
        """List all indexed sources and their child chunk counts."""
        return list_sources()

    def delete_source(self, source_label: str) -> int:
        """Delete all chunks belonging to a source."""
        return delete_source(source_label)

    def clear(self) -> None:
        """Wipe the entire FAISS index and parent store."""
        clear_all()

    def status(self) -> dict:
        """Return current index statistics."""
        return {
            "child_chunks": child_count(),
            "parent_chunks": len(get_parent_store()),
            "sources": list_sources(),
        }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated RAG Pipeline CLI")
    parser.add_argument("--file", type=str, help="Ingest a single file")
    parser.add_argument("--dir", type=str, help="Ingest all supported files in a directory")
    parser.add_argument("--no-recursive", action="store_true", help="Disable recursive directory scan")
    parser.add_argument("--query", type=str, help="Run a retrieval query against the index")
    parser.add_argument("--delete", type=str, help="Delete a source by label")
    parser.add_argument("--status", action="store_true", help="Print index status")
    parser.add_argument("--clear", action="store_true", help="Clear the entire index")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_cli().parse_args()
    pipeline = RAGPipeline()

    if args.clear:
        pipeline.clear()
        print("Index cleared.")

    if args.file:
        added = pipeline.ingest_file(args.file)
        print(f"Ingested '{args.file}': {added} new chunk(s) added.")

    if args.dir:
        report = pipeline.ingest_directory(args.dir, recursive=not args.no_recursive)
        print(
            f"Directory ingestion complete: {report.files_processed} processed, "
            f"{report.files_skipped} skipped, {report.files_failed} failed, "
            f"{report.chunks_added} new chunk(s) added."
        )
        if report.errors:
            for path, err in report.errors.items():
                print(f"  ERROR {path}: {err}")

    if args.delete:
        removed = pipeline.delete_source(args.delete)
        print(f"Deleted {removed} chunk(s) for source '{args.delete}'.")

    if args.query:
        results = pipeline.query(args.query)
        if not results:
            print("No matching passages found.")
        else:
            for i, r in enumerate(results, 1):
                print(f"\n--- Result {i} (Source: {r.source}, score: {r.best_score:.3f}) ---")
                print(r.parent_doc.page_content.strip())

    if args.status or not any(
        [args.clear, args.file, args.dir, args.delete, args.query]
    ):
        info = pipeline.status()
        print(
            f"Child chunks: {info['child_chunks']} | "
            f"Parent chunks: {info['parent_chunks']} | "
            f"Sources: {len(info['sources'])}"
        )
        for src in info["sources"]:
            print(f"  - {src['source']} ({src['chunk_count']} chunks)")


if __name__ == "__main__":
    main()
