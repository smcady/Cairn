"""Orient must only call something settled when there is positive evidence of commitment."""

from cairn.models.graph_types import EdgeType, GraphEdge, GraphNode, IdeaGraph, NodeStatus, NodeType
from cairn.pipeline.renderer import ViewType, render_structured_summary


def _orient(graph: IdeaGraph, ids: list[str]) -> str:
    return render_structured_summary(graph, ViewType.ORIENT, focus_node_ids=ids, topic="t")


def _section(result: str, header: str) -> str:
    if header not in result:
        return ""
    after = result.split(header, 1)[1]
    return after.split("\n\n", 1)[0]


def _prop(nid: str, text: str, **kw) -> GraphNode:
    return GraphNode(id=nid, type=NodeType.PROPOSITION, text=text, **kw)


def test_untested_proposition_is_proposed_not_settled():
    g = IdeaGraph()
    g.add_node(_prop("p", "Maybe use Postgres"))
    result = _orient(g, ["p"])
    assert "SETTLED" not in result
    assert "Maybe use Postgres" in _section(result, "PROPOSED")


def test_high_confidence_proposition_is_settled():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres", confidence=0.8))
    assert "Use Postgres" in _section(_orient(g, ["p"]), "SETTLED")


def test_question_resolution_is_settled():
    g = IdeaGraph()
    g.add_node(GraphNode(id="q", type=NodeType.QUESTION, text="Which DB?", status=NodeStatus.RESOLVED))
    g.add_node(_prop("a", "Postgres"))
    g.add_edge("a", "q", GraphEdge(type=EdgeType.RESOLVES))
    result = _orient(g, ["a", "q"])
    assert "Postgres" in _section(result, "SETTLED")
    assert "answer: Postgres" in _section(result, "RECENTLY RESOLVED")


def test_active_synthesis_is_settled():
    g = IdeaGraph()
    g.add_node(GraphNode(id="s", type=NodeType.SYNTHESIS, text="Hybrid pricing"))
    assert "Hybrid pricing" in _section(_orient(g, ["s"]), "SETTLED")


def test_unanswered_objection_makes_contested():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres", confidence=0.8))
    g.add_node(GraphNode(id="o", type=NodeType.OBJECTION, text="Ops burden too high"))
    g.add_edge("o", "p", GraphEdge(type=EdgeType.CONTRADICTS, timestamp="2026-01-01T00:00:00+00:00"))
    result = _orient(g, ["p"])
    contested = _section(result, "CONTESTED")
    assert "Use Postgres" in contested
    assert "challenged by: Ops burden too high" in contested


def test_rebutted_objection_no_longer_contests():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres", confidence=0.8))
    g.add_node(GraphNode(id="o", type=NodeType.OBJECTION, text="Ops burden too high"))
    g.add_node(GraphNode(id="r", type=NodeType.OBJECTION, text="Managed hosting removes ops burden"))
    g.add_edge("o", "p", GraphEdge(type=EdgeType.CONTRADICTS))
    g.add_edge("r", "o", GraphEdge(type=EdgeType.CONTRADICTS))
    result = _orient(g, ["p"])
    assert "CONTESTED" not in result
    assert "Use Postgres" in _section(result, "SETTLED")


def test_refinement_after_objection_answers_it():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use managed Postgres", confidence=0.8, last_refined_at="2026-02-01T00:00:00+00:00"))
    g.add_node(GraphNode(id="o", type=NodeType.OBJECTION, text="Ops burden too high"))
    g.add_edge("o", "p", GraphEdge(type=EdgeType.CONTRADICTS, timestamp="2026-01-01T00:00:00+00:00"))
    assert "CONTESTED" not in _orient(g, ["p"])


def test_refinement_before_objection_does_not_answer_it():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres", confidence=0.8, last_refined_at="2026-01-01T00:00:00+00:00"))
    g.add_node(GraphNode(id="o", type=NodeType.OBJECTION, text="Ops burden too high"))
    g.add_edge("o", "p", GraphEdge(type=EdgeType.CONTRADICTS, timestamp="2026-02-01T00:00:00+00:00"))
    assert "Use Postgres" in _section(_orient(g, ["p"]), "CONTESTED")


def test_superseded_shows_replacement():
    g = IdeaGraph()
    g.add_node(_prop("p", "Flat-rate pricing", status=NodeStatus.SUPERSEDED))
    g.add_node(GraphNode(id="s", type=NodeType.SYNTHESIS, text="Hybrid pricing"))
    g.add_edge("s", "p", GraphEdge(type=EdgeType.SYNTHESIZES))
    rejected = _section(_orient(g, ["p"]), "REJECTED / SUPERSEDED")
    assert "Flat-rate pricing (superseded)" in rejected
    assert "replaced by: Hybrid pricing" in rejected


def test_disagreement_map_excludes_answered_objections():
    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres"))
    g.add_node(GraphNode(id="o", type=NodeType.OBJECTION, text="Ops burden too high"))
    g.add_node(GraphNode(id="r", type=NodeType.OBJECTION, text="Managed hosting"))
    g.add_edge("o", "p", GraphEdge(type=EdgeType.CONTRADICTS))
    g.add_edge("r", "o", GraphEdge(type=EdgeType.CONTRADICTS))
    result = render_structured_summary(g, ViewType.DISAGREEMENT_MAP)
    assert "Use Postgres" not in result


def test_mutator_records_refinement_time_and_abandonment_reason():
    from cairn.models.events import Event, EventType
    from cairn.pipeline.mutator import apply_event

    g = IdeaGraph()
    g.add_node(_prop("p", "Use Postgres"))
    ref = Event(event_type=EventType.REFINEMENT, payload={"target_node_id": "p", "new_text": "Use managed Postgres"})
    apply_event(g, ref)
    assert g.get_node("p").last_refined_at == ref.timestamp

    apply_event(g, Event(event_type=EventType.ABANDONMENT, payload={"target_node_id": "p", "reason": "too costly"}))
    node = g.get_node("p")
    assert node.status == NodeStatus.PARKED
    assert node.status_reason == "too costly"


def test_stale_cache_schema_triggers_rebuild(tmp_path):
    from cairn.memory.engine import MemoryEngine
    from cairn.models.events import Event, EventLog, EventType

    log = EventLog(str(tmp_path / "c.db"))
    log.append(Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "Real node", "node_id": "real"}))
    log.save_graph_cache({"nodes": {"ghost": {"id": "ghost", "type": "proposition", "text": "stale"}}, "edges": []}, 1)

    engine = MemoryEngine.from_cache(event_log=log)
    assert engine.graph.get_node("ghost") is None
    assert engine.graph.get_node("real") is not None


def _log_with_two_props(tmp_path):
    from cairn.models.events import Event, EventLog, EventType

    log = EventLog(str(tmp_path / "c.db"))
    log.append(Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "First", "node_id": "first"}))
    return log


def test_cache_plus_delta_keeps_cached_nodes(tmp_path):
    from cairn.memory.engine import MemoryEngine
    from cairn.models.events import Event, EventType

    log = _log_with_two_props(tmp_path)
    MemoryEngine.from_cache(event_log=log).save_graph_cache()
    log.append(Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "Second", "node_id": "second"}))

    engine = MemoryEngine.from_cache(event_log=log)
    assert engine.graph.get_node("first") is not None
    assert engine.graph.get_node("second") is not None


async def test_own_writes_are_not_reapplied_by_sync(tmp_path):
    from cairn.memory.engine import MemoryEngine
    from cairn.models.events import ClassifiedEvent, EventType

    log = _log_with_two_props(tmp_path)
    engine = MemoryEngine.from_cache(event_log=log)
    engine.graph.update_node("first", confidence=0.5)
    # Without a vector index only reference-free events apply; use one and check sync is a no-op.
    await engine.ingest_classified([ClassifiedEvent(event_type=EventType.NEW_PROPOSITION, text="Third")])
    assert engine.sync() == 0


def test_sync_applies_other_writers_and_cache_records_applied_id(tmp_path):
    from cairn.memory.engine import MemoryEngine
    from cairn.models.events import Event, EventLog, EventType

    log = _log_with_two_props(tmp_path)
    engine = MemoryEngine.from_cache(event_log=log)
    other = EventLog(str(tmp_path / "c.db"))
    other.append(Event(event_type=EventType.NEW_PROPOSITION, payload={"text": "From SDK", "node_id": "sdk"}))

    # Saving before sync must not claim the other writer's event is in the cache.
    engine.save_graph_cache()
    assert MemoryEngine.from_cache(event_log=log).graph.get_node("sdk") is not None

    assert engine.sync() == 1
    assert engine.graph.get_node("sdk") is not None
