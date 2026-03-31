#!/usr/bin/env python3
"""
Benchmark: old pipeline (standalone Sonnet classifier) vs new pipeline (ingest_classified).

Runs the old classify_exchange() on 3 sample exchanges and records actual token usage.
Then shows what the new pipeline costs for the same work (0 LLM calls, 0 classify latency).

Usage: .venv/bin/python scripts/benchmark_classify.py
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path.cwd() / ".env.local", override=True)

from anthropic import AsyncAnthropic

from cairn.models.graph_types import IdeaGraph
from cairn.pipeline.classifier import classify_exchange
from cairn.utils.metrics import SessionMetrics


EXCHANGES = [
    {
        "label": "Short / low-signal turn",
        "text": (
            "User: ok sounds good, lets move forward with that\n\n"
            "Assistant: Great. I'll start with the resolver changes then move to the hook rewrite."
        ),
        "active_nodes": 0,
    },
    {
        "label": "Medium / substantive decision",
        "text": (
            "User: I think the resolver threshold of 0.82 is too aggressive - "
            "we are dropping too many valid events. Let's try 0.75.\n\n"
            "Assistant: That's reasonable. 0.82 was chosen to prevent false-positive matches "
            "but if drop rates are high in practice we should lower it. I'll update the default "
            "and add a note in the config about the tradeoff."
        ),
        "active_nodes": 4,
    },
    {
        "label": "Long / high-signal architectural discussion",
        "text": (
            "User: I'm thinking about how we can reduce token usage by having the agent instance "
            "that is having the conversation with the user be the same agent that does the "
            "classification needed by cairn, rather than having a different agent having to have "
            "the conversation turns passed to it and run a long prompt on it to classify. "
            "Also I think we need to look at how we can use git to store artifacts that are "
            "referenced in conversations and build pointers to these artifacts in the graph.\n\n"
            "Assistant: The same-agent approach is the right call. The main Claude session already "
            "has the full conversation context and sees active graph nodes via the orient hook. "
            "A separate Sonnet call re-reads everything from scratch - it's paying twice for the "
            "same context. The stop hook block-decision mechanism lets us ask the main session to "
            "classify before the turn closes, at the cost of only the tool call tokens. "
            "For git artifacts: the graph currently stores propositions and events as text. "
            "We could extend node payloads to include an artifact_ref field - a SHA plus path - "
            "so a node like 'switched to async ingest' links to the commit that implemented it. "
            "Git has the what-was-built; Cairn has the why."
        ),
        "active_nodes": 12,
    },
]


def _make_graph(n_nodes: int) -> object:
    """Create a graph with n synthetic active nodes to simulate realistic context size."""
    from cairn.models.graph_types import GraphNode, NodeStatus, NodeType
    graph = IdeaGraph()
    sample_texts = [
        "Resolver threshold controls false-positive rate for node matching",
        "Same-agent classification eliminates redundant context reads",
        "Graph cache enables fast reload without full replay",
        "Stop hook block decision forces classification before turn closes",
        "Git artifact references link graph nodes to code commits",
        "Azure DevOps tickets represent upstream reasoning decisions",
        "Async ingest pipeline needed for meeting transcripts",
        "Team-shared graph requires concurrent write strategy",
        "Evidence strength field quantifies support and contradiction weight",
        "Durability filter prevents ephemeral chatter from polluting graph",
        "VectorIndex enables semantic resolution of node descriptions",
        "SessionMetrics tracks token usage and latency per pipeline stage",
    ]
    import uuid
    for i in range(min(n_nodes, len(sample_texts))):
        node = GraphNode(
            id=uuid.uuid4().hex[:12],
            type=NodeType.PROPOSITION,
            text=sample_texts[i],
            status=NodeStatus.ACTIVE,
        )
        graph.add_node(node)
    return graph


async def benchmark_old_pipeline(exchange: dict, client: AsyncAnthropic) -> dict:
    """Run classify_exchange (the old Sonnet call) and return timing + token metrics."""
    graph = _make_graph(exchange["active_nodes"])
    metrics = SessionMetrics()

    t0 = time.monotonic()
    events = await classify_exchange(
        client=client,
        exchange_text=exchange["text"],
        graph=graph,
        source="benchmark",
        metrics=metrics,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000

    return {
        "events_classified": len(events),
        "llm_calls": metrics.llm_calls,
        "input_tokens": metrics.llm_input_tokens,
        "output_tokens": metrics.llm_output_tokens,
        "total_tokens": metrics.llm_total_tokens,
        "latency_ms": elapsed_ms,
        "events": events,
    }


def benchmark_new_pipeline(old_result: dict) -> dict:
    """New pipeline: events already classified by main session. LLM cost = 0."""
    # Simulate the tool call overhead: ~100 tokens for the block reason injected
    # into the session + ~150 tokens for the cairn_classify tool call itself.
    # These are estimates based on the BLOCK_REASON text length and a typical
    # tool call payload for 1-3 events.
    n_events = old_result["events_classified"]
    estimated_tool_overhead = 100 + (n_events * 80)  # block reason + ~80 tokens/event

    return {
        "events_classified": n_events,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_session_overhead_tokens": estimated_tool_overhead,
        "latency_ms": 0,  # resolver+mutator only, negligible vs LLM
    }


def fmt(n: int | float, unit: str = "") -> str:
    if isinstance(n, float):
        return f"{n:,.0f}{unit}"
    return f"{n:,}{unit}"


async def main() -> None:
    client = AsyncAnthropic()

    print("\n" + "=" * 72)
    print("  CAIRN PIPELINE BENCHMARK: Old (standalone Sonnet) vs New (same-agent)")
    print("=" * 72)

    totals_old = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_ms": 0.0, "llm_calls": 0}
    totals_new = {"estimated_session_overhead_tokens": 0}

    for exchange in EXCHANGES:
        print(f"\n{'─' * 72}")
        print(f"  Scenario: {exchange['label']}")
        print(f"  Active nodes in graph: {exchange['active_nodes']}")
        print(f"{'─' * 72}")

        print("  Running old pipeline (Sonnet API call)... ", end="", flush=True)
        old = await benchmark_old_pipeline(exchange, client)
        print(f"done ({old['latency_ms']:.0f}ms)")

        new = benchmark_new_pipeline(old)

        saved_tokens = old["total_tokens"] - new["estimated_session_overhead_tokens"]
        saved_pct = (saved_tokens / old["total_tokens"] * 100) if old["total_tokens"] else 0

        print(f"\n  {'Metric':<35} {'OLD':>12} {'NEW':>12} {'SAVED':>12}")
        print(f"  {'─'*35} {'─'*12} {'─'*12} {'─'*12}")
        print(f"  {'LLM calls':<35} {fmt(old['llm_calls']):>12} {fmt(new['llm_calls']):>12} {'1':>12}")
        print(f"  {'Input tokens (classifier prompt)':<35} {fmt(old['input_tokens']):>12} {'0':>12} {fmt(old['input_tokens']):>12}")
        print(f"  {'Output tokens (classified events)':<35} {fmt(old['output_tokens']):>12} {'0':>12} {fmt(old['output_tokens']):>12}")
        print(f"  {'Total classifier tokens':<35} {fmt(old['total_tokens']):>12} {'0':>12} {fmt(old['total_tokens']):>12}")
        print(f"  {'Session overhead (est.)':<35} {'0':>12} {fmt(new['estimated_session_overhead_tokens']):>12} {fmt(-new['estimated_session_overhead_tokens']):>12}")
        print(f"  {'Net token savings':<35} {'':>12} {'':>12} {fmt(saved_tokens):>12}")
        print(f"  {'Net savings %':<35} {'':>12} {'':>12} {f'{saved_pct:.0f}%':>12}")
        print(f"  {'Classifier latency':<35} {fmt(old['latency_ms'], 'ms'):>12} {'~0ms':>12} {fmt(old['latency_ms'], 'ms'):>12}")
        print(f"\n  Events identified: {old['events_classified']}")
        for e in old["events"]:
            print(f"    - {e.event_type.value}")

        for k in totals_old:
            totals_old[k] += old[k]
        totals_new["estimated_session_overhead_tokens"] += new["estimated_session_overhead_tokens"]

    # Summary
    total_saved = totals_old["total_tokens"] - totals_new["estimated_session_overhead_tokens"]
    total_saved_pct = (total_saved / totals_old["total_tokens"] * 100) if totals_old["total_tokens"] else 0

    print(f"\n{'=' * 72}")
    print("  TOTALS ACROSS ALL SCENARIOS")
    print(f"{'=' * 72}")
    print(f"  {'Metric':<40} {'OLD':>10} {'NEW':>10} {'SAVED':>10}")
    print(f"  {'─'*40} {'─'*10} {'─'*10} {'─'*10}")
    print(f"  {'LLM calls':<40} {fmt(totals_old['llm_calls']):>10} {'0':>10} {fmt(totals_old['llm_calls']):>10}")
    print(f"  {'Total classifier tokens':<40} {fmt(totals_old['total_tokens']):>10} {'0':>10} {fmt(totals_old['total_tokens']):>10}")
    print(f"  {'Session overhead (est.)':<40} {'0':>10} {fmt(totals_new['estimated_session_overhead_tokens']):>10} {'':>10}")
    print(f"  {'Net token savings':<40} {'':>10} {'':>10} {fmt(total_saved):>10}")
    print(f"  {'Net savings %':<40} {'':>10} {'':>10} {f'{total_saved_pct:.0f}%':>10}")
    print(f"  {'Total classifier latency eliminated':<40} {fmt(totals_old['latency_ms'], 'ms'):>10} {'~0ms':>10} {fmt(totals_old['latency_ms'], 'ms'):>10}")
    print()
    print("  Note: 'new pipeline' token cost is incurred in the main Claude session,")
    print("  not as a separate API call. No extra billing event; no added round-trip.")
    print()


if __name__ == "__main__":
    asyncio.run(main())
