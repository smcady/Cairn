"""DECISION events and direct node-ID references."""

from unittest.mock import AsyncMock, MagicMock

from cairn.models.events import ClassifiedEvent, Event, EventType, missing_content_fields
from cairn.models.graph_types import GraphNode, IdeaGraph, NodeStatus, NodeType
from cairn.pipeline.mutator import apply_event
from cairn.pipeline.renderer import ViewType, render_structured_summary
from cairn.pipeline.resolver import resolve_classified_event, resolve_node_reference


def _graph() -> IdeaGraph:
    g = IdeaGraph()
    g.add_node(GraphNode(id="aaaaaaaaaaaa", type=NodeType.PROPOSITION, text="Use Postgres"))
    g.add_node(GraphNode(id="bbbbbbbbbbbb", type=NodeType.PROPOSITION, text="Use MongoDB"))
    g.add_node(GraphNode(id="cccccccccccc", type=NodeType.QUESTION, text="Which database?"))
    return g


def _index_never_matches() -> MagicMock:
    idx = MagicMock()
    idx.search = AsyncMock(return_value=[("zzzzzzzzzzzz", 0.1)])
    return idx


# --- node ID references -----------------------------------------------------

async def test_bare_id_resolves_without_vector_search():
    g = _graph()
    idx = _index_never_matches()
    assert await resolve_node_reference("aaaaaaaaaaaa", g, idx) == ("aaaaaaaaaaaa", 1.0)
    idx.search.assert_not_called()


async def test_bracketed_id_with_text_resolves():
    g = _graph()
    assert (await resolve_node_reference("[aaaaaaaaaaaa] Use Postgres", g, _index_never_matches()))[0] == "aaaaaaaaaaaa"


async def test_id_of_inactive_node_does_not_resolve():
    g = _graph()
    g.update_node("aaaaaaaaaaaa", status=NodeStatus.PARKED)
    assert (await resolve_node_reference("aaaaaaaaaaaa", g, _index_never_matches()))[0] is None


async def test_unknown_id_falls_back_to_vector_search():
    g = _graph()
    idx = _index_never_matches()
    assert (await resolve_node_reference("deadbeef0000", g, idx))[0] is None
    idx.search.assert_called_once()


# --- DECISION resolution -----------------------------------------------------

async def test_decision_on_existing_proposal_with_question_and_rejection():
    g = _graph()
    ce = ClassifiedEvent(
        event_type=EventType.DECISION,
        target_node_description="aaaaaaaaaaaa",
        question_node_description="cccccccccccc",
        rejected_node_descriptions=["bbbbbbbbbbbb"],
        rationale="Relational data and team familiarity",
    )
    resolved, drop = await resolve_classified_event(ce, g, _index_never_matches())
    assert drop is None
    assert resolved.payload["target_node_id"] == "aaaaaaaaaaaa"
    assert resolved.payload["question_node_id"] == "cccccccccccc"
    assert resolved.payload["rejected_node_ids"] == ["bbbbbbbbbbbb"]


async def test_decision_with_unresolvable_target_and_no_text_drops():
    ce = ClassifiedEvent(event_type=EventType.DECISION, target_node_description="something unmatched")
    resolved, drop = await resolve_classified_event(ce, _graph(), _index_never_matches())
    assert resolved is None and drop.unresolved_description == "something unmatched"


async def test_decision_with_unresolvable_target_but_text_creates_new():
    ce = ClassifiedEvent(event_type=EventType.DECISION, target_node_description="unmatched", text="Use SQLite")
    resolved, _ = await resolve_classified_event(ce, _graph(), _index_never_matches())
    assert resolved.payload["text"] == "Use SQLite"
    assert "target_node_id" not in resolved.payload


def test_decision_requires_text_or_target():
    assert missing_content_fields(ClassifiedEvent(event_type=EventType.DECISION)) == ["text or target_node_description"]
    assert missing_content_fields(ClassifiedEvent(event_type=EventType.DECISION, text="x")) == []


# --- DECISION mutation and rendering -----------------------------------------

def _decide_postgres(g: IdeaGraph) -> Event:
    event = Event(event_type=EventType.DECISION, payload={
        "target_node_id": "aaaaaaaaaaaa",
        "question_node_id": "cccccccccccc",
        "rejected_node_ids": ["bbbbbbbbbbbb"],
        "rationale": "Relational data",
    })
    apply_event(g, event)
    return event


def test_decision_marks_target_resolves_question_and_parks_alternatives():
    g = _graph()
    event = _decide_postgres(g)
    decided = g.get_node("aaaaaaaaaaaa")
    assert decided.decided_at == event.timestamp
    assert decided.decision_rationale == "Relational data"
    assert g.get_node("cccccccccccc").status == NodeStatus.RESOLVED
    rejected = g.get_node("bbbbbbbbbbbb")
    assert rejected.status == NodeStatus.PARKED
    assert rejected.status_reason == "rejected in favor of: Use Postgres"


def test_decision_with_new_text_creates_decided_proposition():
    g = IdeaGraph()
    event = Event(event_type=EventType.DECISION, payload={"text": "Ship weekly", "node_id": "dddddddddddd"})
    apply_event(g, event)
    node = g.get_node("dddddddddddd")
    assert node.type == NodeType.PROPOSITION and node.decided_at == event.timestamp


def test_decided_low_confidence_node_is_settled_and_rejected_shows_reason():
    g = _graph()
    _decide_postgres(g)
    result = render_structured_summary(
        g, ViewType.ORIENT, focus_node_ids=["aaaaaaaaaaaa", "bbbbbbbbbbbb"], topic="db"
    )
    settled = result.split("SETTLED", 1)[1].split("\n\n", 1)[0]
    assert "[aaaaaaaaaaaa] Use Postgres (decided" in settled
    rejected = result.split("REJECTED / SUPERSEDED", 1)[1]
    assert "[bbbbbbbbbbbb] Use MongoDB (parked)" in rejected
    assert "rejected in favor of: Use Postgres" in rejected


def test_decision_log_leads_with_decisions():
    g = _graph()
    _decide_postgres(g)
    log = render_structured_summary(g, ViewType.DECISION_LOG)
    assert log.index("### Decisions") < log.index("### Parked")
    assert "Why: Relational data" in log


def test_decision_survives_replay():
    from cairn.pipeline.mutator import replay_events

    g = _graph()
    seed = [
        Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "Use Postgres", "node_id": "aaaaaaaaaaaa"}),
        Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "Use MongoDB", "node_id": "bbbbbbbbbbbb"}),
        Event(event_type=EventType.NEW_QUESTION, payload={"text": "Which database?", "node_id": "cccccccccccc"}),
    ]
    decision = Event(event_type=EventType.DECISION, payload={
        "target_node_id": "aaaaaaaaaaaa", "question_node_id": "cccccccccccc", "rejected_node_ids": ["bbbbbbbbbbbb"],
    })
    replay_events(g, seed + [decision])
    assert g.get_node("aaaaaaaaaaaa").decided_at == decision.timestamp
    assert g.get_node("bbbbbbbbbbbb").status == NodeStatus.PARKED
