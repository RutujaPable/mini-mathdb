"""Tests for reasoning over the problem and paper graph."""

from pathlib import Path

from src.local_store import LocalGraph
from src.problem_inference import (
    bridges, conditional_statuses, derive_implications, ladder_progress, what_follows,
)

ROOT = Path(__file__).resolve().parents[1]


def _graph(extra_entities=(), extra_rels=()):
    return LocalGraph(
        [{"name": n, "category": "Conjecture", "status": s, "origin": o} for n, s, o in extra_entities],
        [{"source": a, "target": b, "relationship": k, "origin": o} for a, b, k, o in extra_rels],
    )


def test_chain_gives_new_implication():
    g = _graph([("A", "open", ""), ("B", "open", ""), ("C", "open", "")],
               [("A", "B", "IMPLIES", ""), ("B", "C", "IMPLIES", "")])
    out = derive_implications(g)
    assert [(d["source"], d["target"]) for d in out] == [("A", "C")]
    assert out[0]["layer"] == "inferred"
    assert out[0]["uses_recent"] is False


def test_derived_link_flagged_when_it_needs_a_recent_edge():
    g = _graph([("A", "open", ""), ("B", "open", ""), ("C", "open", "recent")],
               [("A", "B", "IMPLIES", ""), ("B", "C", "IMPLIES", "recent")])
    assert derive_implications(g)[0]["uses_recent"] is True


def test_special_case_points_from_general_to_special():
    # Twin primes is a special case of Polignac, so Polignac => Twin primes, never the reverse
    g = _graph([("Twin", "open", ""), ("Polignac", "open", ""), ("Gaps", "solved", "")],
               [("Twin", "Polignac", "SPECIAL_CASE_OF", ""), ("Twin", "Gaps", "IMPLIES", "")])
    pairs = {(d["source"], d["target"]) for d in derive_implications(g)}
    assert ("Polignac", "Gaps") in pairs
    assert ("Twin", "Polignac") not in pairs


def test_conditional_status_forward_and_not_for_settled():
    g = _graph([("RH", "verified", ""), ("LH", "open", ""), ("DH", "open", ""), ("PNT", "solved", "")],
               [("RH", "LH", "IMPLIES", ""), ("LH", "DH", "IMPLIES", ""), ("RH", "PNT", "IMPLIES", "")])
    rows = {(r["target"], r["effect"]) for r in conditional_statuses(g)}
    assert rows == {("LH", "holds"), ("DH", "holds")}  # PNT is already solved


def test_open_premise_gives_no_conditional_status():
    g = _graph([("A", "open", ""), ("B", "open", "")], [("A", "B", "IMPLIES", "")])
    assert conditional_statuses(g) == []


def test_disproved_propagates_backward():
    g = _graph([("M", "open", ""), ("R", "disproved", "")], [("M", "R", "IMPLIES", "")])
    rows = conditional_statuses(g)
    assert [(r["target"], r["effect"]) for r in rows] == [("M", "fails")]


def test_what_follows_both_directions():
    g = _graph([("A", "open", ""), ("B", "open", ""), ("C", "open", "")],
               [("A", "B", "IMPLIES", ""), ("B", "C", "IMPLIES", "")])
    mid = what_follows(g, "B")
    assert [r["name"] for r in mid["if_true"]] == ["C"]
    assert [r["name"] for r in mid["if_false"]] == ["A"]


def test_bridge_only_exists_because_of_recent_layer():
    g = _graph(
        [("A1", "open", ""), ("A2", "open", ""), ("B1", "open", ""), ("B2", "open", ""), ("N", "open", "recent")],
        [("A1", "A2", "IMPLIES", ""), ("B1", "B2", "IMPLIES", ""),
         ("N", "A1", "IMPLIES", "recent"), ("N", "B1", "IMPLIES", "recent")],
    )
    found = bridges(g)
    assert len(found) == 1 and found[0]["logical"] is True
    # without the recent entries there is nothing to report
    old = _graph([("A1", "open", ""), ("A2", "open", ""), ("B1", "open", ""), ("B2", "open", "")],
                 [("A1", "A2", "IMPLIES", ""), ("B1", "B2", "IMPLIES", "")])
    assert bridges(old) == []


def test_thematic_bridge_is_labelled_not_logical():
    g = _graph([("A", "open", ""), ("B", "open", ""), ("P", "", "recent")],
               [("P", "A", "RELATED_TO", "recent"), ("P", "B", "RELATED_TO", "recent")])
    g.entities[2]["category"] = "Paper"
    out = bridges(g)
    assert out and out[0]["logical"] is False


def test_ladder_fraction_is_distance_in_the_exponent_only():
    g = _graph([("Old", "solved", ""), ("New", "reported", ""), ("Goal", "open", "")])
    g.ladders = [{"name": "x", "meaning": "m", "target": "Goal", "target_value": 1.0,
                  "points": [{"entity": "Old", "value": 2.0, "label": "2", "year": 1973},
                             {"entity": "New", "value": 1.9, "label": "1.9", "year": 2026}]}]
    steps = ladder_progress(g)[0]["steps"]
    assert steps[0]["fraction"] == 0.0 and abs(steps[1]["fraction"] - 0.1) < 1e-9


def test_real_seed_shows_rh_consequences_and_marks_them_conditional():
    g = LocalGraph.load()
    assert g.get("Riemann Hypothesis")["status"] == "verified"
    rows = {r["target"]: r for r in conditional_statuses(g) if r["because"] == "Riemann Hypothesis"}
    assert "Density Hypothesis" in rows and "Lindelöf Hypothesis" in rows
    assert rows["Density Hypothesis"]["tier"] == "verified"
    assert rows["Density Hypothesis"]["uses_recent"] is True


def test_real_seed_papers_have_sources_and_review_status():
    g = LocalGraph.load()
    papers = [e for e in g.entities if e["category"] == "Paper"]
    assert len(papers) >= 10
    for p in papers:
        assert p["url"].startswith("http"), p["name"]
        assert p["review"], p["name"]
        assert p["authors"] and p["date"], p["name"]


def test_real_seed_has_goldbach_twin_bridge_via_implication():
    g = LocalGraph.load()
    logical = [b for b in bridges(g) if b["logical"]]
    assert any("Twin Prime Conjecture" in b["group_a"] + b["group_b"] and "Goldbach's Conjecture" in b["group_a"] + b["group_b"] for b in logical)


def test_seed_derived_links_are_marked_inferred():
    g = LocalGraph.load()
    inferred = [r for r in g.relationships if r["layer"] == "inferred" and r["relationship"] == "IMPLIES"]
    assert any(r["source"] == "Riemann Hypothesis" and r["target"] == "Density Hypothesis" for r in inferred)
