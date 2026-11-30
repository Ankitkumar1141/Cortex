"""Labeled evaluation datasets for router, tool-calling, and RAG quality."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RouterCase:
    """A single labeled intent-routing test case."""

    id: str
    query: str
    expected_route: str  # "chat" | "rag" | "tools"
    history: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class ToolCase:
    """A labeled tool-calling execution test case."""

    id: str
    query: str
    expected_tool: str
    expected_substring: str = ""


@dataclass(frozen=True)
class RAGCase:
    """A labeled RAG retrieval + generation quality test case."""

    id: str
    query: str
    expected_facts: tuple[str, ...] = field(default_factory=tuple)


EVAL_SAMPLE_SOURCE = "__eval_sample_architecture__.md"

EVAL_SAMPLE_DOC = """# Project Aurora — Internal Architecture Notes

## Overview
Project Aurora is an internal telemetry service written in Python 3.12 using FastAPI and PostgreSQL 16.
It ingests device heartbeats over gRPC on port 9090 and exposes a REST health endpoint at `/healthz` on port 8080.

## Storage & Retention
Raw heartbeat events are partitioned daily in PostgreSQL and retained for 30 days.
Aggregated hourly metrics are exported to Amazon S3 in Apache Parquet format every 60 minutes.

## Alerting Thresholds
- PagerDuty high-severity alert triggers if heartbeat ingestion latency exceeds 450 ms for 5 consecutive minutes.
- Slack `#aurora-ops` warning triggers if error rate exceeds 1.5% over a 10-minute rolling window.

## Ownership
The on-call rotation is managed by the Platform Reliability team, and the primary service owner is Priya Nair.
"""

ROUTER_CASES: list[RouterCase] = [
    # --- chat ---
    RouterCase(
        id="chat_greeting",
        query="Hello! How are you doing today?",
        expected_route="chat",
        note="Simple greeting",
    ),
    RouterCase(
        id="chat_coding",
        query="Write a Python function to reverse a linked list.",
        expected_route="chat",
        note="Pure coding help",
    ),
    RouterCase(
        id="chat_concept",
        query="Explain the difference between TCP and UDP in simple terms.",
        expected_route="chat",
        note="General concept explanation",
    ),
    RouterCase(
        id="chat_writing",
        query="Draft a polite two-sentence follow-up email after an interview.",
        expected_route="chat",
        note="Writing assistance",
    ),
    # --- rag ---
    RouterCase(
        id="rag_doc_alerting",
        query="According to my uploaded document, what latency triggers a PagerDuty alert in Project Aurora?",
        expected_route="rag",
        note="Explicitly references uploaded document",
    ),
    RouterCase(
        id="rag_doc_retention",
        query="In the file I uploaded, how long are raw heartbeat events retained?",
        expected_route="rag",
        note="Explicitly references uploaded file",
    ),
    RouterCase(
        id="rag_doc_owner",
        query="Who is the primary service owner mentioned in my knowledge base notes?",
        expected_route="rag",
        note="Explicitly references knowledge base",
    ),
    RouterCase(
        id="rag_doc_summary",
        query="Summarize the key points from my uploaded report.",
        expected_route="rag",
        note="Document summary request",
    ),
    # --- tools ---
    RouterCase(
        id="tools_url",
        query="Summarize this page: https://example.com/article",
        expected_route="tools",
        note="Deterministic URL override",
    ),
    RouterCase(
        id="tools_calculator",
        query="Use the calculator to compute (145 * 38) + 275.",
        expected_route="tools",
        note="Arithmetic calculation",
    ),
    RouterCase(
        id="tools_unit",
        query="Convert 72 kilometers per hour to meters per second.",
        expected_route="tools",
        note="Unit conversion",
    ),
    RouterCase(
        id="tools_datetime",
        query="What is the current date and time in Asia/Kolkata?",
        expected_route="tools",
        note="Live date/time lookup",
    ),
]

TOOL_CASES: list[ToolCase] = [
    ToolCase(
        id="tool_calc",
        query="Calculate (145 * 38) + 275 using the calculator tool.",
        expected_tool="calculator",
        expected_substring="5,785",
    ),
    ToolCase(
        id="tool_unit_dist",
        query="Convert 100 kilometers to miles using the unit_converter tool.",
        expected_tool="unit_converter",
        expected_substring="62",
    ),
    ToolCase(
        id="tool_time",
        query="What is the current date and time in UTC? Use get_current_datetime.",
        expected_tool="get_current_datetime",
        expected_substring="UTC",
    ),
    ToolCase(
        id="tool_unit_temp",
        query="Convert 25 celsius to fahrenheit using the unit_converter tool.",
        expected_tool="unit_converter",
        expected_substring="77",
    ),
]

RAG_CASES: list[RAGCase] = [
    RAGCase(
        id="rag_ports",
        query="What ports and protocols does Project Aurora use for heartbeats and health checks?",
        expected_facts=("9090", "gRPC", "8080", "/healthz"),
    ),
    RAGCase(
        id="rag_storage",
        query="How long are raw heartbeat events stored, and how are hourly metrics exported?",
        expected_facts=("30 days", "PostgreSQL", "S3", "Parquet"),
    ),
    RAGCase(
        id="rag_alerts",
        query="What are the PagerDuty and Slack alerting thresholds in Project Aurora?",
        expected_facts=("450", "5", "1.5%", "#aurora-ops"),
    ),
    RAGCase(
        id="rag_owner",
        query="Which team manages on-call rotation and who is the primary service owner?",
        expected_facts=("Platform Reliability", "Priya Nair"),
    ),
]
