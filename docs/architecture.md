# Architecture

Cairn maintains a persistent reasoning graph and uses a multi-stage pipeline to classify, resolve, and mutate cognitive events from text input.

![The log is the truth. The graph is a view.](assets/log-and-graph.svg)

## Pipeline (per turn)

```
Text input
    ↓
[classify]        Typed cognitive events with plain-text node references
    ↓
[resolver.py]     Vector search maps text descriptions → existing graph node IDs (or drops)
    ↓
[mutator.py]      Deterministic graph mutations (create nodes, add edges, update confidence/status)
    ↓
[vector_index]    Embed new/updated nodes for future retrieval
```

Classification has two entry points that share resolve → mutate (`MemoryEngine._resolve_and_mutate`):

- **Same-agent (Claude Code)**: the Stop hook (`scripts/hook_ingest.py`, no Cairn imports) returns `{"decision": "block"}` asking the main Claude session to call the `cairn_classify` MCP tool once per turn. The tool takes a typed `list[ClassifiedEvent]`; its description (`prompts/agent_classify.txt`) carries the classification rules. No separate LLM call and no API key.
- **Standalone classifier (SDK wrapper, `harness_ingest`)**: `pipeline/classifier.py` makes one tool-use call (`claude-sonnet-4-5-20250929`, prompt `prompts/classifier.txt`) with the exchange text and active nodes as `[{type, text}]`, no IDs.

Stages:

- **Validate**: events missing their required content (`REQUIRED_CONTENT_FIELDS` in `models/events.py`) are dropped before resolution.
- **Resolve** (`pipeline/resolver.py`): embeds each `*_node_description` field and searches the VectorIndex. Default threshold: 0.82 cosine similarity. Required refs that fail resolution → event dropped. Optional refs silently omitted.
- **Mutate** (`pipeline/mutator.py`): deterministic graph operations, one handler per event type (13). No LLM call.
- **Index** (`utils/vector_index.py`): embeds new/updated nodes via pluggable `EmbeddingProvider`. Default: local fastembed (BAAI/bge-small-en-v1.5, 384-dim). With `VOYAGE_API_KEY`: Voyage AI voyage-3-lite (512-dim). Hash-based dedup skips re-embedding unchanged text.
- **Render** (`pipeline/renderer.py`): `render_structured_summary()` (deterministic) and `render_narrative()` (LLM prose; falls back to structured for graphs ≤ 3 nodes).

**Node references**: classification usually produces plain-text descriptions, and the resolver maps them to nodes by vector search. A reference may instead be a node ID (bare `a1b2c3d4e5f6` or `[a1b2c3d4e5f6] text`), which resolves exactly; orient output shows IDs so the session agent can cite them. The standalone classifier never sees IDs, so it always uses descriptions.

## Decisions

`DECISION` records commitment, separately from confidence. It either marks an existing proposition as decided (`target_node_id`) or creates a new decided proposition (`text`). It can also resolve a question (`question_node_id`) and park the alternatives it rules out (`rejected_node_ids`, with `status_reason` "rejected in favor of: ..."). Decided nodes carry `decided_at` and `decision_rationale`. The decision log lists them first; orient treats them as settled unless an objection is live.

## Orientation semantics (`renderer.py`)

Orient sorts the nodes a search returns into sections. Callers pass every hit, including inactive ones; the renderer decides.

- **SETTLED**: active proposition or synthesis with no live objection that was decided, resolves a question, is a synthesis, or has confidence ≥ 0.7.
- **CONTESTED**: has a live objection or sits in an active tension. An objection stops being live when the objection node is inactive, is itself contradicted, or the target was refined after it (`last_refined_at`).
- **PROPOSED**: active and uncontested but without evidence of commitment.
- **OPEN QUESTIONS / RECENTLY RESOLVED** (with the answer).
- **REJECTED / SUPERSEDED**: with the replacing synthesis/frame or the abandonment reason (`status_reason`).

The disagreement map uses the same live-objection rule.

## Data Model

- **Events** (`models/events.py`): Append-only SQLite event log with WAL mode. All state changes are events with typed payloads validated by Pydantic. Graph is rebuilt from events via `replay_events()`, or loaded from a JSON snapshot in the `graph_cache` table plus newer events (`MemoryEngine.from_cache`). The snapshot carries `IdeaGraph.SCHEMA_VERSION` (bump it when node fields or mutation rules change); a mismatch forces a full rebuild. `MemoryEngine.last_event_id` is the newest event reflected in the in-memory graph: the cache is saved against it, and `sync()` applies only events other processes appended after it, so long-lived processes (the MCP server) never re-apply their own writes.
- **Graph** (`models/graph_types.py`): NetworkX MultiDiGraph wrapped in `IdeaGraph`. 9 node types (PROPOSITION, QUESTION, TENSION, TERRITORY, EVIDENCE, OBJECTION, SYNTHESIS, FRAME, ABSTRACTION), 10 edge types. Nodes carry confidence scores, status lifecycle, depth tracking, and version history.
- **Embeddings** (`utils/vector_index.py`): `VectorIndex` backed by `node_embeddings` SQLite table (same file as EventLog). Pluggable provider via `EmbeddingProvider` protocol (`utils/embedding_providers.py`). Default: fastembed BAAI/bge-small-en-v1.5 (384-dim, local ONNX). Optional: Voyage AI voyage-3-lite (512-dim, requires `VOYAGE_API_KEY`). Provider auto-detected from env. Switching providers automatically invalidates stale embeddings. In-memory numpy cache for fast cosine similarity.

## MemoryEngine (`memory/engine.py`)

Central coordinator. Owns event log, graph, vector index, and Anthropic client. `ingest(text, source)` runs the full pipeline. `rebuild_from_log()` replays all events to reconstruct in-memory graph state on startup. `search_nodes(query, k)` provides semantic search.

## SDK Wrapper (`integrations/anthropic.py`)

Drop-in `AsyncAnthropic` replacement that auto-ingests every exchange into the reasoning graph. One import change gives automatic capture:

```python
from cairn.integrations.anthropic import AsyncAnthropic
client = AsyncAnthropic()  # or AsyncAnthropic(cairn_db="path/to/db")
```

Ingest is fire-and-forget via `asyncio.create_task` — never adds latency to API responses. All ingest errors are caught and logged, never raised.

Engine instances are cached per db_path in `_engine_registry.py` (singleton pattern, thread-safe).

## MCP Server (`mcp_server.py`)

FastMCP server exposing the reasoning graph as tools for Claude Code and other MCP clients:
- `cairn_classify(events)` — record pre-classified events (resolve → mutate only)
- `harness_status` — graph stats + current state summary
- `harness_query(view)` — structured views: current_state, disagreement_map, coverage_report, decision_log
- `harness_ingest(content, source)` — classify (LLM) → resolve → mutate, for content from outside the conversation
- `harness_search(query, k)` — semantic search over indexed nodes
- `harness_orient(topic, k)` — orientation snapshot focused on a topic
- `harness_trace(node_id)` — event history for one node with hash-chain check
- `harness_debug(content, source)` — full ingest decision trail as JSON

## Plugin packaging

The repo is the plugin (`.claude-plugin/plugin.json`, `hooks/hooks.json`). `scripts/bootstrap.sh` creates a venv in `${CLAUDE_PLUGIN_DATA}/.venv` on SessionStart and on first MCP launch (`scripts/run-mcp.sh`), guarded by a lock directory. Hooks run through `scripts/run-hook.sh`, which exits quietly until the venv exists. The DB and `.env.local` default to `${CLAUDE_PROJECT_DIR}`. The plugin installs `cairn[voyage]` so a `VOYAGE_API_KEY` works without extra steps (a fallback to local embeddings would delete stored Voyage embeddings); the venv reinstalls when that install spec, `pyproject.toml`, or the plugin root changes. Every runtime dependency has an upper version bound because the plugin installs fresh from PyPI. `tests/test_plugin_packaging.py` enforces these rules plus matching versions and hook timeouts in seconds.

## LLM Models

| Stage | Model |
|-------|-------|
| Classifier (Claude Code) | the user's own Claude session, via `cairn_classify` |
| Classifier (SDK, `harness_ingest`) | `claude-sonnet-4-5-20250929` |
| Embeddings (default) | `BAAI/bge-small-en-v1.5` via fastembed (local) |
| Embeddings (optional) | `voyage-3-lite` via Voyage AI (set `VOYAGE_API_KEY`) |
| Renderer (narrative) | `claude-sonnet-4-5-20250929` |

## Structured Output

Classifier uses **tool use** (not `messages.parse()` with `output_format`) to get structured Pydantic output from the LLM. See [design-decisions/structured-output.md](design-decisions/structured-output.md).

`ClassifiedEvent` uses `str = ""` (not `str | None`) for optional string fields — nullable unions (`anyOf`) add grammar complexity.

## Merge Detector (`utils/merge_detector.py`)

Deduplicates similar nodes. Two modes: lexical (SequenceMatcher, threshold 0.80) and semantic (VectorIndex cosine similarity, threshold 0.92). Merge logic: keep node with more edges, transfer all edges, take higher confidence, mark loser as SUPERSEDED.
