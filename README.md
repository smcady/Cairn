<p align="center">
  <img src="docs/assets/cairn-logo.png" alt="Cairn" width="1500">
</p>

# Cairn

Your AI knows what you said. It doesn't know what you decided.

AI memory stores content -- what was discussed, what was mentioned, what came up. None of it stores cognitive structure: which positions are settled, which were rejected and why, which questions are still open. Ask an AI about something you resolved three sessions ago and it surfaces everything -- proposal and rejection, old draft and final decision -- with equal weight and no sense of which is current.

Cairn maintains a typed reasoning graph -- propositions, contradictions, refinements, syntheses, tensions -- with confidence scores and lifecycle status. An LLM with access to this graph knows *the state of your thinking*, not just a flat log of things you said.

![Retrieval memory vs reasoning memory](docs/assets/retrieval-vs-reasoning.svg?v=2)

---

## Quick Start (Claude Code)

In Claude Code:

```
/plugin marketplace add smcady/Cairn
/plugin install cairn@cairn-marketplace
```

Restart the session. The first session installs Cairn's Python environment in the plugin data directory (about 30 seconds).

**No API keys required.** Your Claude session classifies its own turns, and embeddings run locally (fastembed). For higher-quality embeddings, optionally add a [Voyage AI](https://www.voyageai.com/) key to `.env.local` in your project:
```
VOYAGE_API_KEY=pa-...    # optional: auto-detected, upgrades embedding quality
```

The graph is stored at `cairn.db` in your project root. Add `cairn.db*` to your project's `.gitignore`.

Cairn has two integration surfaces: the Claude Code plugin above, and a Python library for your own Anthropic SDK applications ([below](#using-cairn-in-your-own-application)).

---

## Using cairn with Claude Code

The plugin wires up three things:

- **Orient hook** (`UserPromptSubmit`) -- before Claude sees your prompt, Cairn searches the graph and injects what's settled, contested, open, merely proposed, and rejected on that topic.
- **Classify hook** (`Stop`) -- after each response, Claude records any durable reasoning from that turn (positions, decisions, objections, questions) by calling `cairn_classify`. You'll see one extra tool call per turn; turns with nothing durable record an empty list.
- **MCP server** -- tools for querying the graph directly.

<details>
<summary>Setup without the plugin system</summary>

```bash
git clone https://github.com/smcady/Cairn.git cairn && cd cairn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Then, from any project you want to use Cairn in:
```bash
cairn init
```

This writes the Stop and Orient hooks to `.claude/settings.json`, the MCP server to `.mcp.json`, and initializes `./cairn.db`. Restart your Claude Code session afterward.

For fully manual setup, see [.mcp.json.example](.mcp.json.example) for the MCP server template. Hooks go in `.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [{"matcher": "", "hooks": [{"type": "command",
      "command": "/path/to/cairn/.venv/bin/python /path/to/cairn/scripts/hook_ingest.py"}]}],
    "UserPromptSubmit": [{"matcher": "", "hooks": [{"type": "command",
      "command": "CAIRN_DB=\"/path/to/db\" /path/to/cairn/.venv/bin/python /path/to/cairn/scripts/hook_orient.py",
      "timeout": 10}]}]
  }
}
```

Replace all `/path/to/` values with absolute paths.
</details>

### MCP Tools

| Tool | When to use it |
|------|---------------|
| `harness_orient(topic)` | Before answering on any topic discussed in prior sessions |
| `harness_query('decision_log')` | "What did we decide about X?" |
| `harness_query('current_state')` | "Where do things stand overall?" |
| `harness_query('disagreement_map')` | "What's still unresolved?" |
| `harness_search(query)` | Find specific nodes before re-opening a discussion |
| `harness_status` | Quick graph overview at session start |
| `harness_trace(node_id)` | "How did we arrive at this position?" |
| `cairn_classify(events)` | Called automatically after each turn to record durable reasoning |

### What you'll see

For a concrete example of what Cairn captures from a 4-turn pricing conversation, including classifier output, confidence changes, and tool responses, see [docs/walkthrough.md](docs/walkthrough.md).

After a few conversations, `harness_status` returns the current state of your reasoning graph:

```
## Graph Stats
  total_nodes: 42
  total_edges: 38
  active: 35
  resolved: 5
  propositions: 28
  questions: 8
  tensions: 2

## Active Propositions
- [a1b2c3d4e5f6] (confidence: 0.8, support: 2, challenges: 0)
  Ship with project-level .mcp.json as the default configuration
- [b2c3d4e5f6a1] (confidence: 0.7, support: 1, challenges: 1)
  SQLite is sufficient for single-user deployment

## Open Questions
- [c3d4e5f6a1b2] Does the classifier correctly handle purely operational
  exchanges (no reasoning content) by producing zero events?

## Syntheses
- [d4e5f6a1b2c3] The event log is the truth; the graph is a derived view.
  Any node's current status is computed from the full chain of events
  that touch it.
```

---

## Using cairn in your own application

If you're building an agent or application with the Anthropic SDK, cairn integrates as a library. You control the capture and retrieval loop.

The library path runs its own classifier call, so it needs `ANTHROPIC_API_KEY` in your environment or `.env.local`.

**Capture** -- one import change. Every `messages.create()` and `messages.stream()` call auto-ingests into the graph as a background task.

```python
# Before
from anthropic import AsyncAnthropic

# After
from cairn.integrations.anthropic import AsyncAnthropic
```

**Retrieval** -- query the graph before each turn and inject context into the system prompt. You decide when and how to orient.

```python
import cairn
cairn.init(db_path="./my_project.db")  # or set CAIRN_DB env var

# Orient on a topic: returns structured summary of settled/contested/open
context = await cairn.orient("pricing strategy")

# Query a specific view: current_state, decision_log, disagreement_map, coverage_report
decisions = cairn.query("decision_log")

# Direct engine access for search
engine = cairn.get_engine()
results = await engine.search_nodes("usage-based pricing", k=5)
```

For a complete agent loop with automatic orientation before each turn, see [examples/agent_loop.py](examples/agent_loop.py).

---

## How It Works

Every captured exchange runs through a classify, resolve, mutate pipeline:

```
Content
  |  [classify]      Typed cognitive events, with plain-text references to existing ideas
  |  [resolve]       Vector search maps those references to graph nodes
  |  [mutate]        Deterministic graph mutations
  |  [vector index]  Embed new/updated nodes
  v
Event Log (immutable)  +  Reasoning Graph (derived)
```

In Claude Code, the classify step is done by your own Claude session via `cairn_classify`, since it already has the conversation in context. In the SDK and `harness_ingest`, a separate Claude call does it.

The event log is the truth -- append-only, ordered, every typed cognitive event. The reasoning graph is a view derived from it -- nodes are ideas, edges are typed relationships, every node carries a status computed from the full event chain. A contradiction lowers a proposal's confidence and marks it contested until the objection is answered (rebutted, or the proposal is refined); a synthesis can supersede the positions it combines. Orientation only calls a position settled when there is evidence of commitment (it answered a question, is a synthesis, or has strong support); everything else is shown as proposed, and rejected ideas appear with what replaced them. The AI reads the graph, not the history.

---

## Configuration

Each user builds their own graph; the database is gitignored. For details on scoping options and how capture works across surfaces, see [docs/configuration.md](docs/configuration.md).

---

## Prerequisites

- Python 3.12+ (the plugin creates its own virtual environment)
- [ANTHROPIC_API_KEY](https://console.anthropic.com/) -- only for the SDK library path and `harness_ingest`; not needed for the Claude Code plugin
- [VOYAGE_API_KEY](https://www.voyageai.com/) -- optional. Use Anthropic's embedding partner for higher-quality vector embeddings (local fastembed used by default)

## Tests

```bash
.venv/bin/python -m pytest tests/ -m "not integration"   # unit tests (no API keys needed)
.venv/bin/python -m pytest tests/ -m integration          # integration tests (requires API keys)
.venv/bin/python -m pytest tests/                          # everything
```

---

## Known Limitations

See [docs/limitations.md](docs/limitations.md) for a full list. Key points:

- **One extra tool call per turn** -- the Stop hook asks Claude to classify each turn; replacing this with background classification is planned
- **Single-user system** -- each person builds their own graph; shared team memory is out of scope for this implementation
- **Classifier is domain-dependent** -- tested on business strategy conversations; may need tuning for other domains
- **Confidence scoring** -- evidence-strength-weighted deltas are implemented, but no recency decay yet

## Further Reading

- [Beyond Retrieval: A Case for Reasoning Memory](https://shawncady.substack.com/p/a-case-for-reasoning-memory) -- the full argument

## Community

Questions or ideas? Start a [discussion](https://github.com/smcady/Cairn/discussions).

## License

MIT
