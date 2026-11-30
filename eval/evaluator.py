"""Evaluators for router accuracy, tool-call success rate, and RAG answer quality."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

import chatbot_backend
from eval.dataset import (
    EVAL_SAMPLE_DOC,
    EVAL_SAMPLE_SOURCE,
    RAG_CASES,
    ROUTER_CASES,
    TOOL_CASES,
    RAGCase,
    RouterCase,
    ToolCase,
)
from rag import delete_source, ingest_text, retrieve


def _extract_text(content: Any) -> str:
    """Extract plain text from either a string or Gemini-style content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content) if content else ""


class RAGJudgeScore(BaseModel):
    """Structured LLM-as-judge rubric for RAG answer quality."""

    context_relevance: int = Field(
        ge=1,
        le=5,
        description="1-5: How relevant the retrieved context is to answering the question.",
    )
    faithfulness: int = Field(
        ge=1,
        le=5,
        description="1-5: How strictly the answer is grounded in the retrieved context without hallucinations.",
    )
    answer_relevance: int = Field(
        ge=1,
        le=5,
        description="1-5: How accurately and completely the answer addresses the user's question.",
    )
    reasoning: str = Field(
        description="Brief 1-2 sentence justification for the scores."
    )


@dataclass
class RouterCaseResult:
    id: str
    expected: str
    predicted: str
    passed: bool
    note: str = ""
    error: str = ""


@dataclass
class ToolCaseResult:
    id: str
    expected_tool: str
    invoked_tools: list[str]
    tool_invoked: bool
    tool_succeeded: bool
    answer_ok: bool
    passed: bool
    error: str = ""


@dataclass
class RAGCaseResult:
    id: str
    query: str
    retrieved_chunks: int
    context_relevance: int
    faithfulness: int
    answer_relevance: int
    has_citation: bool
    fact_coverage: float
    reasoning: str = ""
    error: str = ""


@dataclass
class EvalReport:
    router_results: list[RouterCaseResult] = field(default_factory=list)
    tool_results: list[ToolCaseResult] = field(default_factory=list)
    rag_results: list[RAGCaseResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "router_results": [asdict(r) for r in self.router_results],
            "tool_results": [asdict(r) for r in self.tool_results],
            "rag_results": [asdict(r) for r in self.rag_results],
        }


async def evaluate_router(cases: list[RouterCase] = ROUTER_CASES) -> list[RouterCaseResult]:
    """Evaluate intent router accuracy on labeled cases."""
    results: list[RouterCaseResult] = []
    for case in cases:
        messages = [HumanMessage(content=h) for h in case.history]
        messages.append(HumanMessage(content=case.query))
        try:
            out = await chatbot_backend.router_node({"messages": messages, "route": "chat"})
            predicted = out.get("route", "")
            results.append(
                RouterCaseResult(
                    id=case.id,
                    expected=case.expected_route,
                    predicted=predicted,
                    passed=(predicted == case.expected_route),
                    note=case.note,
                )
            )
        except Exception as exc:
            results.append(
                RouterCaseResult(
                    id=case.id,
                    expected=case.expected_route,
                    predicted="",
                    passed=False,
                    note=case.note,
                    error=str(exc),
                )
            )
    return results


async def evaluate_tools(cases: list[ToolCase] = TOOL_CASES) -> list[ToolCaseResult]:
    """Evaluate tool-call invocation and execution success rate."""
    results: list[ToolCaseResult] = []
    for case in cases:
        cfg = {"configurable": {"thread_id": f"eval-tool-{case.id}-{uuid.uuid4().hex[:8]}"}}
        try:
            state = await chatbot_backend.chatbot.ainvoke(
                {"messages": [HumanMessage(content=case.query)]},
                config=cfg,
            )
            messages = state.get("messages", [])
            invoked: list[str] = []
            tool_msgs: list[ToolMessage] = []
            final_text = ""

            for msg in messages:
                if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                        if name:
                            invoked.append(name)
                elif isinstance(msg, ToolMessage):
                    tool_msgs.append(msg)
                elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                    text = _extract_text(msg.content)
                    if text:
                        final_text = text

            tool_invoked = case.expected_tool in invoked
            matching_tool_msgs = [
                m for m in tool_msgs if getattr(m, "name", "") == case.expected_tool
            ]
            tool_succeeded = bool(matching_tool_msgs) and all(
                getattr(m, "status", "success") != "error"
                and bool(_extract_text(m.content).strip())
                and not _extract_text(m.content).strip().lower().startswith("error:")
                for m in matching_tool_msgs
            )
            normalized_text = final_text.lower().replace(",", "")
            normalized_expected = case.expected_substring.lower().replace(",", "")
            answer_ok = bool(final_text.strip()) and (
                not normalized_expected or normalized_expected in normalized_text
            )
            passed = tool_invoked and tool_succeeded and answer_ok
            results.append(
                ToolCaseResult(
                    id=case.id,
                    expected_tool=case.expected_tool,
                    invoked_tools=invoked,
                    tool_invoked=tool_invoked,
                    tool_succeeded=tool_succeeded,
                    answer_ok=answer_ok,
                    passed=passed,
                )
            )
        except Exception as exc:
            results.append(
                ToolCaseResult(
                    id=case.id,
                    expected_tool=case.expected_tool,
                    invoked_tools=[],
                    tool_invoked=False,
                    tool_succeeded=False,
                    answer_ok=False,
                    passed=False,
                    error=str(exc),
                )
            )
    return results


async def evaluate_rag(cases: list[RAGCase] = RAG_CASES) -> list[RAGCaseResult]:
    """Evaluate RAG retrieval + generation quality using LLM-as-judge."""
    judge_llm = chatbot_backend.llm.with_structured_output(RAGJudgeScore)
    results: list[RAGCaseResult] = []

    for case in cases:
        try:
            retrieved = retrieve(case.query)
            context_text = "\n\n".join(r.to_context_block() for r in retrieved)

            rag_out = await chatbot_backend.rag_node(
                {"messages": [HumanMessage(content=case.query)], "route": "rag"}
            )
            ai_msgs = rag_out.get("messages", [])
            answer = _extract_text(ai_msgs[-1].content) if ai_msgs else ""

            has_citation = "(Source:" in answer or EVAL_SAMPLE_SOURCE in answer
            if case.expected_facts:
                hits = sum(
                    1 for fact in case.expected_facts if fact.lower() in answer.lower()
                )
                fact_coverage = hits / len(case.expected_facts)
            else:
                fact_coverage = 1.0

            judge_prompt = (
                "You are an impartial RAG evaluator. Score the system output from 1 (poor) to 5 (excellent).\n\n"
                f"Question:\n{case.query}\n\n"
                f"Retrieved Context:\n{context_text or '(none)'}\n\n"
                f"Generated Answer:\n{answer or '(empty)'}\n"
            )
            score: RAGJudgeScore = await judge_llm.ainvoke(
                [HumanMessage(content=judge_prompt)]
            )

            results.append(
                RAGCaseResult(
                    id=case.id,
                    query=case.query,
                    retrieved_chunks=len(retrieved),
                    context_relevance=score.context_relevance,
                    faithfulness=score.faithfulness,
                    answer_relevance=score.answer_relevance,
                    has_citation=has_citation,
                    fact_coverage=round(fact_coverage, 3),
                    reasoning=score.reasoning,
                )
            )
        except Exception as exc:
            results.append(
                RAGCaseResult(
                    id=case.id,
                    query=case.query,
                    retrieved_chunks=0,
                    context_relevance=0,
                    faithfulness=0,
                    answer_relevance=0,
                    has_citation=False,
                    fact_coverage=0.0,
                    error=str(exc),
                )
            )
    return results


def _compute_summary(report: EvalReport) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    if report.router_results:
        total = len(report.router_results)
        correct = sum(1 for r in report.router_results if r.passed)
        per_route: dict[str, dict[str, Any]] = {}
        for route in ("chat", "rag", "tools"):
            subset = [r for r in report.router_results if r.expected == route]
            if subset:
                hits = sum(1 for r in subset if r.passed)
                per_route[route] = {
                    "correct": hits,
                    "total": len(subset),
                    "accuracy": round(hits / len(subset), 3),
                }
        summary["router"] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 3),
            "per_route": per_route,
        }

    if report.tool_results:
        total = len(report.tool_results)
        invoked = sum(1 for r in report.tool_results if r.tool_invoked)
        succeeded = sum(1 for r in report.tool_results if r.tool_succeeded)
        passed = sum(1 for r in report.tool_results if r.passed)
        summary["tools"] = {
            "total": total,
            "tool_invoked_rate": round(invoked / total, 3),
            "tool_execution_success_rate": round(succeeded / total, 3),
            "end_to_end_pass_rate": round(passed / total, 3),
        }

    if report.rag_results:
        valid = [r for r in report.rag_results if not r.error]
        total = len(report.rag_results)
        if valid:
            n = len(valid)
            summary["rag"] = {
                "total": total,
                "evaluated": n,
                "avg_context_relevance": round(sum(r.context_relevance for r in valid) / n, 2),
                "avg_faithfulness": round(sum(r.faithfulness for r in valid) / n, 2),
                "avg_answer_relevance": round(sum(r.answer_relevance for r in valid) / n, 2),
                "citation_rate": round(sum(1 for r in valid if r.has_citation) / n, 3),
                "avg_fact_coverage": round(sum(r.fact_coverage for r in valid) / n, 3),
            }
        else:
            summary["rag"] = {"total": total, "evaluated": 0}

    return summary


async def run_evaluation(
    suite: str = "all",
    limit: int | None = None,
) -> EvalReport:
    """Run selected evaluation suite(s) with a clean temporary RAG fixture."""
    report = EvalReport()
    ingest_text(EVAL_SAMPLE_DOC, source_label=EVAL_SAMPLE_SOURCE)
    try:
        if suite in ("all", "router"):
            cases = ROUTER_CASES[:limit] if limit else ROUTER_CASES
            report.router_results = await evaluate_router(cases)
        if suite in ("all", "tools"):
            cases = TOOL_CASES[:limit] if limit else TOOL_CASES
            report.tool_results = await evaluate_tools(cases)
        if suite in ("all", "rag"):
            cases = RAG_CASES[:limit] if limit else RAG_CASES
            report.rag_results = await evaluate_rag(cases)
    finally:
        delete_source(EVAL_SAMPLE_SOURCE)

    report.summary = _compute_summary(report)
    return report
