"""CLI runner for the chatbot evaluation suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chatbot_backend
from eval.evaluator import EvalReport, run_evaluation


def _print_report(report: EvalReport) -> None:
    s = report.summary

    if report.router_results:
        r = s["router"]
        print(f"\n=== Router Accuracy: {r['correct']}/{r['total']} ({r['accuracy']*100:.1f}%) ===")
        for route, stats in r["per_route"].items():
            print(f"  - {route}: {stats['correct']}/{stats['total']} ({stats['accuracy']*100:.1f}%)")
        for item in report.router_results:
            status = "PASS" if item.passed else "FAIL"
            err = f" | err={item.error}" if item.error else ""
            print(f"  [{status}] {item.id}: expected={item.expected} got={item.predicted}{err}")

    if report.tool_results:
        t = s["tools"]
        print(
            f"\n=== Tool-Call Success: invoked={t['tool_invoked_rate']*100:.1f}% | "
            f"exec_ok={t['tool_execution_success_rate']*100:.1f}% | "
            f"e2e_pass={t['end_to_end_pass_rate']*100:.1f}% ==="
        )
        for item in report.tool_results:
            status = "PASS" if item.passed else "FAIL"
            err = f" | err={item.error}" if item.error else ""
            print(
                f"  [{status}] {item.id}: expected={item.expected_tool} "
                f"invoked={item.invoked_tools} exec_ok={item.tool_succeeded} "
                f"answer_ok={item.answer_ok}{err}"
            )

    if report.rag_results:
        g = s["rag"]
        print(f"\n=== RAG Answer Quality (LLM-as-Judge, n={g['evaluated']}/{g['total']}) ===")
        if g["evaluated"] > 0:
            print(
                f"  Context Relevance: {g['avg_context_relevance']}/5 | "
                f"Faithfulness: {g['avg_faithfulness']}/5 | "
                f"Answer Relevance: {g['avg_answer_relevance']}/5"
            )
            print(
                f"  Citation Rate: {g['citation_rate']*100:.1f}% | "
                f"Fact Coverage: {g['avg_fact_coverage']*100:.1f}%"
            )
        for item in report.rag_results:
            if item.error:
                print(f"  [ERR] {item.id}: {item.error}")
            else:
                print(
                    f"  [OK] {item.id}: ctx={item.context_relevance}/5 "
                    f"faith={item.faithfulness}/5 ans={item.answer_relevance}/5 "
                    f"cite={item.has_citation} facts={item.fact_coverage*100:.0f}%"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chatbot Evaluation Suite")
    parser.add_argument(
        "--suite",
        choices=("all", "router", "tools", "rag"),
        default="all",
        help="Which evaluation suite to run",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max cases per suite (useful for quick smoke tests)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to write JSON results",
    )
    args = parser.parse_args()

    report = chatbot_backend.run_async(run_evaluation(suite=args.suite, limit=args.limit))
    _print_report(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
