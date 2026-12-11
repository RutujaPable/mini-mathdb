"""Reasoning over the graph of problems and papers.

Four things the software can show that no single source states:

1. derive_implications  - chains of stated implications give new links (A => B, B => C, so A => C).
2. conditional_statuses - if a claim is accepted, which other problems change status as a consequence.
3. bridges              - groups of problems that were unconnected before the recent papers were added
                          and are connected after, with the path that joins them.
4. ladder_progress      - how far each recent result moves along a numeric scale toward a conjecture.

Everything here is a suggestion computed from stated links. A derived link is only as reliable as
the links it is built from, and a conditional status is only as reliable as the claim it depends on.
"""

from __future__ import annotations

from collections import deque

from src.local_store import LocalGraph

PROBLEM_STATUSES = {"open", "progress", "reported", "verified", "solved", "disproved"}
# how much weight a claim carries as a premise, strongest first
TIERS = {"solved": 3, "verified": 2, "reported": 1}
TIER_TEXT = {
    "solved": "an established result",
    "verified": "machine-verified, human review pending",
    "reported": "a claim in a preprint, not verified",
}


def _is_problem(entity: dict) -> bool:
    return entity.get("status") in PROBLEM_STATUSES and entity.get("category") != "Paper"


def implication_edges(graph: LocalGraph) -> dict[str, list[tuple[str, dict]]]:
    """Directed 'if A holds then B holds' edges between problems, read from stated links.

    IMPLIES a->b gives a=>b. SPECIAL_CASE_OF a->b (a is a special case of b) gives b=>a,
    because the general statement contains the special one. EQUIVALENT_TO goes both ways.
    """
    problems = {e["name"] for e in graph.entities if _is_problem(e)}
    out: dict[str, list[tuple[str, dict]]] = {n: [] for n in problems}
    for r in graph.relationships:
        a, b, kind = r["source"], r["target"], r["relationship"]
        if a not in problems or b not in problems:
            continue
        if r.get("layer") == "inferred":
            continue  # derive from stated links only, never from our own derivations
        if kind == "IMPLIES":
            out[a].append((b, r))
        elif kind == "SPECIAL_CASE_OF":
            out[b].append((a, r))
        elif kind == "EQUIVALENT_TO":
            out[a].append((b, r))
            out[b].append((a, r))
    return out


def _paths_from(start: str, edges: dict[str, list[tuple[str, dict]]]) -> dict[str, list[tuple[str, str, dict]]]:
    """Shortest implication path from start to every reachable node: node -> [(from, to, edge)...]."""
    seen: dict[str, list[tuple[str, str, dict]]] = {start: []}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt, edge in edges.get(cur, []):
            if nxt not in seen:
                seen[nxt] = seen[cur] + [(cur, nxt, edge)]
                queue.append(nxt)
    return seen


def _chain_text(path: list[tuple[str, str, dict]]) -> str:
    names = [path[0][0]] + [step[1] for step in path]
    return " ⇒ ".join(names)


def derive_implications(graph: LocalGraph) -> list[dict]:
    """New 'A implies C' links that follow from chains of stated implications.

    Each result carries the chain and whether any step comes from the recent-papers layer,
    which is what makes it a link that could not be drawn before those papers were added.
    """
    edges = implication_edges(graph)
    direct = {(a, b) for a, outs in edges.items() for b, _ in outs}
    results = []
    for a in sorted(edges):
        for b, path in _paths_from(a, edges).items():
            if b == a or (a, b) in direct or len(path) < 2:
                continue
            uses_recent = any(step[2].get("origin") == "recent" for step in path)
            steps = "; ".join(f"{s} ⇒ {t}: {e['evidence'] or 'stated'}" for s, t, e in path)
            results.append({
                "source": a, "target": b, "relationship": "IMPLIES", "layer": "inferred",
                "data_source": "demo", "status": "approved", "origin": "recent" if uses_recent else "",
                "evidence": f"Derived by chaining: {_chain_text(path)}. {steps}",
                "chain": [a] + [s[1] for s in path],
                "uses_recent": uses_recent,
            })
    return results


def _closure_tables(graph: LocalGraph):
    edges = implication_edges(graph)
    down = {n: _paths_from(n, edges) for n in edges}
    return edges, down


def conditional_statuses(graph: LocalGraph) -> list[dict]:
    """Status changes that follow if an accepted or claimed result stands.

    forward: S is solved/verified/reported and S => T, so T holds if S does.
    backward: D is disproved and U => D, so U is false.
    Only problems that are not already settled are reported.
    """
    _, down = _closure_tables(graph)
    by_name = {e["name"]: e for e in graph.entities}
    # a claim whose status rests on a recent paper (PROVES / FORMALIZES from the recent layer)
    rests_on_recent = {r["target"] for r in graph.relationships
                       if r.get("origin") == "recent" and r["relationship"] in ("PROVES", "FORMALIZES")}
    rows = []
    for s, reach in down.items():
        tier = by_name[s]["status"]
        if tier in TIERS:
            for t, path in reach.items():
                if t == s or not path:
                    continue
                target = by_name[t]
                if target["status"] in ("solved", "verified", "disproved"):
                    continue
                rows.append({
                    "target": t, "effect": "holds", "because": s, "tier": tier, "tier_text": TIER_TEXT[tier],
                    "own_status": target["status"], "chain": [s] + [x[1] for x in path],
                    "uses_recent": any(x[2].get("origin") == "recent" for x in path) or s in rests_on_recent,
                })
        elif tier == "disproved":
            pass
    for u, reach in down.items():
        for d, path in reach.items():
            if d != u and path and by_name[d]["status"] == "disproved" and by_name[u]["status"] != "disproved":
                rows.append({
                    "target": u, "effect": "fails", "because": d, "tier": "disproved", "tier_text": "disproved",
                    "own_status": by_name[u]["status"], "chain": [u] + [x[1] for x in path],
                    "uses_recent": False,
                })
    rows.sort(key=lambda r: (-TIERS.get(r["tier"], 0), r["target"]))
    return rows


def what_follows(graph: LocalGraph, name: str) -> dict:
    """For one problem: what holds if it is true, and what must fail if it is false."""
    entity = graph.get(name)
    if entity is None or not _is_problem(entity):
        return {"if_true": [], "if_false": []}
    edges, down = _closure_tables(graph)
    key = entity["name"]
    by_name = {e["name"]: e for e in graph.entities}
    if_true = [
        {"name": t, "status": by_name[t]["status"], "chain": [key] + [x[1] for x in p]}
        for t, p in down.get(key, {}).items() if t != key and p
    ]
    if_false = []
    for u, reach in down.items():
        path = reach.get(key)
        if u != key and path:
            if_false.append({"name": u, "status": by_name[u]["status"], "chain": [u] + [x[1] for x in path]})
    return {"if_true": sorted(if_true, key=lambda r: r["name"]), "if_false": sorted(if_false, key=lambda r: r["name"])}


def _components(nodes: set[str], links: list[tuple[str, str]]) -> dict[str, int]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in links:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    comp: dict[str, int] = {}
    n_comp = 0
    for start in sorted(nodes):
        if start in comp:
            continue
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp[cur] = n_comp
            stack.extend(adj[cur] - set(comp))
        n_comp += 1
    return comp


def bridges(graph: LocalGraph) -> list[dict]:
    """Groups of older problems that the recent papers connect for the first time.

    'Before' uses only entities and links that were not added from the recent-papers layer.
    A bridge is a pair of groups that are separate before and joined after; the shortest
    joining path is shown. If every step is an implication the bridge is logical, otherwise
    it is thematic (shared method or subject), which is weaker and is labelled as such.
    """
    problem_like = {e["name"] for e in graph.entities if _is_problem(e) or e["category"] == "Paper"}
    old_nodes = {e["name"] for e in graph.entities if _is_problem(e) and e.get("origin") != "recent"}
    rels = [r for r in graph.relationships if r.get("layer") != "inferred"]
    old_links = [(r["source"], r["target"]) for r in rels
                 if r.get("origin") != "recent" and r["source"] in old_nodes and r["target"] in old_nodes]
    old_comp = _components(old_nodes, old_links)

    adj: dict[str, list[tuple[str, dict]]] = {n: [] for n in problem_like}
    for r in rels:
        if r["source"] in problem_like and r["target"] in problem_like:
            adj[r["source"]].append((r["target"], r))
            adj[r["target"]].append((r["source"], r))

    members: dict[int, list[str]] = {}
    for n, c in old_comp.items():
        members.setdefault(c, []).append(n)

    logical_kinds = ("IMPLIES", "SPECIAL_CASE_OF", "EQUIVALENT_TO")

    def search(only_logical: bool) -> dict[tuple[int, int], list]:
        found: dict[tuple[int, int], list] = {}
        for start in sorted(old_nodes):
            prev: dict[str, tuple[str, dict] | None] = {start: None}
            queue = deque([start])
            while queue:
                cur = queue.popleft()
                for nxt, r in adj[cur]:
                    if only_logical and r["relationship"] not in logical_kinds:
                        continue
                    if nxt not in prev:
                        prev[nxt] = (cur, r)
                        queue.append(nxt)
            for end in old_nodes:
                if end <= start or end not in prev or old_comp[start] == old_comp[end]:
                    continue
                path, cur = [], end
                while prev[cur] is not None:
                    p, r = prev[cur]
                    path.append((p, cur, r))
                    cur = p
                path.reverse()
                groups = {old_comp[start], old_comp[end]}
                middle = {n for step in path for n in (step[0], step[1]) if n in old_comp}
                if any(old_comp[n] not in groups for n in middle):
                    continue  # passes through a third group: that pair is already covered by shorter bridges
                key = tuple(sorted(groups))
                if key not in found or len(path) < len(found[key]):
                    found[key] = path
        return found

    best = search(True)  # a purely logical connection is preferred when one exists
    for key, path in search(False).items():
        best.setdefault(key, path)

    out = []
    for (ca, cb), path in best.items():
        logical = all(r["relationship"] in logical_kinds for _, _, r in path)
        out.append({
            "group_a": sorted(members[ca]), "group_b": sorted(members[cb]),
            "start": path[0][0], "end": path[-1][1], "hops": len(path), "logical": logical,
            "steps": [{"from": a, "to": b, "relationship": r["relationship"], "evidence": r["evidence"]} for a, b, r in path],
        })
    out.sort(key=lambda b: (b["hops"], b["start"]))
    return out


def ladder_progress(graph: LocalGraph) -> list[dict]:
    """Where each recent result sits between the old record and the conjecture it approaches.

    The measure is the distance in a single numeric exponent only. It says how far the number
    moved, not how hard the remaining gap is, and it is not a measure of difficulty.
    """
    by_name = {e["name"]: e for e in graph.entities}
    rows = []
    for ladder in getattr(graph, "ladders", []):
        points = ladder["points"]
        start, target = points[0]["value"], ladder["target_value"]
        span = start - target
        steps = []
        for p in points:
            ent = by_name.get(p["entity"], {})
            closed = (start - p["value"]) / span if span else 0.0
            steps.append({**p, "status": ent.get("status", ""), "review": ent.get("credit", ""), "fraction": max(0.0, min(1.0, closed))})
        rows.append({"name": ladder["name"], "meaning": ladder["meaning"], "target": ladder["target"],
                     "target_value": target, "steps": steps})
    return rows
