"""Phase 7: LangChain Tool Wrapper."""

from __future__ import annotations

from langchain_core.tools import tool

from rag.retriever import retrieve
from rag.store import child_count

_DESCRIPTION = (
    "Search the user's personal knowledge base built from their uploaded documents "
    "(PDFs, Word files, text files, notes, manuals, reports, etc.). "
    "Use this tool when the user asks about content in their own files, "
    "references 'my document', 'the uploaded file', 'the report', 'my notes', etc. "
    "Input: a precise question or keyword query. "
    "Returns cited passages from the matching documents. "
    "If the knowledge base is empty, the tool will say so."
)


@tool(description=_DESCRIPTION)
def search_knowledge_base(query: str) -> str:
    """Search the user's personal knowledge base built from uploaded documents."""
    if child_count() == 0:
        return (
            "The knowledge base is currently empty. "
            "Please upload documents first using the '📚 Knowledge Base' panel in the sidebar."
        )

    results = retrieve(query)
    if not results:
        return (
            f"No relevant passages found in the knowledge base for: '{query}'. "
            "Try rephrasing your question, or verify that the relevant documents have been uploaded."
        )

    lines = [f"Found {len(results)} relevant passage(s) from the knowledge base:\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"--- Passage {i} [Source: {r.source} | "
            f"relevance: {r.best_score:.3f} | "
            f"{r.child_hits} child hit(s)] ---"
        )
        lines.append(r.parent_doc.page_content.strip())
        lines.append("")

    lines.append(
        "IMPORTANT: Answer the user's question using ONLY the passages above. "
        "Cite your sources in the format (Source: <document name>). "
        "If the passages don't contain enough information, say so clearly."
    )
    return "\n".join(lines)
