import json

from src.config import SEED_GRAPH_PATH
from src.local_store import LocalGraph, to_dot


def test_seed_graph_is_consistent():
    graph = LocalGraph.load()
    raw = json.loads(SEED_GRAPH_PATH.read_text(encoding="utf-8"))
    # No relationship in the file was dropped for a missing endpoint.
    assert len(graph.relationships) == len(raw["relationships"])
    assert len(graph.entities) == len(raw["entities"])
    assert {e["status"] for e in graph.entities} <= {"", "open", "progress", "reported", "verified", "solved", "disproved"}


def test_search_exact_then_substring():
    graph = LocalGraph.load()
    hits = graph.search("  riemann   HYPOTHESIS ")
    assert hits[0]["name"] == "Riemann Hypothesis"
    assert any(h["name"] == "Generalized Riemann Hypothesis" for h in hits)
    assert graph.search("") == []
    assert graph.search("zzzz-not-there") == []


def test_filters_and_connections():
    graph = LocalGraph.load()
    assert all(e["status"] == "open" for e in graph.list_entities(statuses=["open"]))
    conns = {(c["direction"], c["relationship"], c["other_name"]) for c in graph.connections("Riemann Hypothesis")}
    assert ("outgoing", "IMPLIES", "Lindelöf Hypothesis") in conns
    assert ("incoming", "IMPLIES", "Mertens Conjecture") in conns


def test_neighbourhood_hops():
    graph = LocalGraph.load()
    one, _ = graph.neighborhood("Riemann Hypothesis", hops=1)
    two, _ = graph.neighborhood("Riemann Hypothesis", hops=2)
    assert len(two) >= len(one) >= 4


def test_dangling_relationships_are_dropped_and_overlay_merges():
    base = LocalGraph([{"name": "A"}], [{"source": "A", "target": "B", "relationship": "IMPLIES"}])
    assert base.relationships == []
    overlay = {"entities": [{"name": "B", "data_source": "session"}], "relationships": []}
    merged = LocalGraph.load(overlay=overlay)
    assert merged.get("b")["data_source"] == "session"
    assert merged.stats()["session_added"] == 1


def test_dot_escapes_quotes():
    dot = to_dot([{"name": 'He said "hi"', "status": "open"}], [])
    assert '\\"hi\\"' in dot


def test_slugs_and_lookup():
    from src.local_store import slugify
    assert slugify("Fermat's Last Theorem") == "fermats-last-theorem"
    assert slugify("Navier–Stokes Existence and Smoothness") == "navier-stokes-existence-and-smoothness"
    graph = LocalGraph.load()
    assert graph.find("lindelof-hypothesis")["name"] == "Lindelöf Hypothesis"
    assert graph.find("Riemann Hypothesis")["name"] == "Riemann Hypothesis"
    assert graph.find("no-such-thing") is None
    slugs = [slugify(e["name"]) for e in graph.entities]
    assert len(slugs) == len(set(slugs))  # every URL is unique


def test_tag_counts_and_status_vocabulary():
    graph = LocalGraph.load()
    counts = dict(graph.tag_counts())
    assert counts["number theory"] >= 5
    assert {e["status"] for e in graph.entities} <= {"", "open", "progress", "reported", "verified", "solved", "disproved"}
