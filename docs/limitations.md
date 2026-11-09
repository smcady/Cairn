# Known Limitations

Cairn is a working proof of concept. These are the boundaries of what it can and cannot do today, and where future work would improve it.

## Architecture

**Single-user, single-session.** The graph is a local SQLite file. Concurrent writes from multiple processes are not guarded by application-level locks (SQLite provides its own write lock, but the in-memory graph does not). Do not run multiple ingests simultaneously against the same database.

**No conversation deduplication.** If the same exchange is ingested twice (e.g., via both the Stop hook and the SDK wrapper), it produces duplicate events. There is no idempotency check on ingest.

**Graph size is untested at scale.** The test suite exercises graphs up to ~100 nodes. Performance characteristics at 1,000 or 10,000 nodes are unknown. The vector index is loaded into memory on startup; large graphs will increase memory use and cold-start time.

## Classifier

**Domain-dependent accuracy.** The classifier is tested on business strategy conversations (pricing, architecture, hiring). It uses a durability filter to skip ephemeral content, but how well it distinguishes durable reasoning from transient chatter depends on the domain. Technical debugging sessions, stream-of-consciousness brainstorming, and rapid iteration with backtracking are untested.

**LLM non-determinism.** The classifier uses Claude Sonnet to extract typed events. Identical input may produce different events across runs. The test suite accounts for this with soft assertions where classifier behavior varies, but graph content is not strictly reproducible.

**Over- and under-extraction.** The classifier may extract noise (operational statements as propositions) or miss structure (implicit contradictions, unstated constraints). The graph reflects what the classifier finds, not the full reasoning that occurred.

## Resolution

**Fixed similarity threshold.** The resolver uses a 0.82 cosine similarity threshold to match event descriptions to existing graph nodes. This is conservative (prefers gaps over wrong connections) but is not tunable per domain. Precise technical domains may need a lower threshold; vague domains may need a higher one.

**Required references must resolve.** If the classifier describes a target node that the resolver cannot match, the entire event is dropped. This prevents bad edges but can also lose valid events when the description is unusual or the target was recently added and not yet indexed.

## Confidence Scoring

**No recency weighting.** Confidence updates account for evidence strength (variable deltas based on classifier-assessed strength from 0.0-1.0) but not recency. Old evidence carries the same weight as new evidence.

**No decay.** Old contradictions have the same weight as new ones. In a long-lived graph, stale positions may carry inappropriately low confidence from challenges that were effectively resolved but not formally marked as such.

## Capture

**One extra tool call per turn.** In Claude Code, the Stop hook blocks once per turn and asks Claude to call `cairn_classify`. This adds latency and a visible tool call after every response, including turns with nothing to record. Replacing it with background classification is planned.

**Classification quality depends on the session model.** Same-agent classification uses whatever model the session runs, guided by the `cairn_classify` tool description rather than the tuned standalone classifier prompt and its eval coverage.

**No auto-capture outside Claude Code.** The Stop and UserPromptSubmit hooks are Claude Code features. Other MCP clients can query the graph but won't auto-capture conversations unless the model calls `harness_ingest` explicitly, which is advisory and not guaranteed.

## Embeddings

**Switching embedding providers clears the index.** If `VOYAGE_API_KEY` stops being found (for example, `.env.local` isn't in the project root), Cairn falls back to local embeddings and deletes the stored Voyage embeddings. Nothing re-embeds them automatically, so search returns nothing until nodes are re-indexed.

## Retrieval

**Availability is not use.** The graph can represent the current state of thinking with precision. Whether the agent actually consults it before responding is a separate question. The orient hook and MCP server instructions nudge toward proactive use, but there is no enforcement mechanism. This is an agent behavior problem, not a memory architecture problem.

**Narrative rendering is unverified.** For graphs larger than 3 nodes, the structured summary can optionally be passed through an LLM for prose rendering. The fidelity of this narrative is not tested. Prefer structured views (`cairn.query()`, MCP `harness_query`) for authoritative graph state.

