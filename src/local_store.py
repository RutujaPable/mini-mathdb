"""Zero-setup, read-only graph backend backed by data/seed_graph.json.

Used automatically when Neo4j credentials are not configured, so reviewers can try
the app without any account or database. An optional per-session overlay lets a
visitor add the entities and relationships they approved to *their own* view of the
graph; nothing is written to disk or shared between visitors.
"""

from __future__ import annotations

import json
import textwrap
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.config import SEED_GRAPH_PATH
from src.text_utils import normalize_name


STATUS_LABELS = {
    "open": "open",
    "progress": "open · progress reported",
    "reported": "claimed in a preprint · unverified",
    "verified": "machine-verified · human review pending",
    "solved": "solved",
    "disproved": "disproved",
}


def slugify(name: str) -> str:
    """URL-safe name: 'Lindelöf Hypothesis' -> 'lindelof-hypothesis'."""
    text = unicodedata.normalize("NFKD", str(name).replace("–", "-").replace("—", "-").replace("'", "").replace("’", "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class LocalGraph:
    def __init__(self, entities: list[dict], relationships: list[dict]):
        self.entities: list[dict] = []
        self._by_key: dict[str, dict] = {}
        for item in entities:
            key = normalize_name(str(item.get("name", "")))
            if not key or key in self._by_key:
                continue
            record = {
                "name": str(item["name"]).strip(),
                "category": item.get("category") or "Concept",
                "description": item.get("description") or "",
                "status": item.get("status") or "",
                "tags": list(item.get("tags") or []),
                "credit": item.get("credit") or "",
                "lean": item.get("lean") or "",
                "lean_note": item.get("lean_note") or "",
                "data_source": item.get("data_source") or "demo",
                "source_title": item.get("source_title") or "",
                "origin": item.get("origin") or "",  # "recent" = added from the recent-papers file
                "authors": item.get("authors") or "",
                "date": item.get("date") or "",
                "url": item.get("url") or "",
                "review": item.get("review") or "",
            }
            self._by_key[key] = record
            self.entities.append(record)
        self.ladders: list[dict] = []
        self.relationships: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for rel in relationships:
            src, tgt = normalize_name(str(rel.get("source", ""))), normalize_name(str(rel.get("target", "")))
            kind = rel.get("relationship")
            if src not in self._by_key or tgt not in self._by_key or not kind:
                continue  # dangling edges are dropped, never invented
            sig = (src, kind, tgt)
            if sig in seen:
                continue
            seen.add(sig)
            self.relationships.append(
                {
                    "source": self._by_key[src]["name"],
                    "target": self._by_key[tgt]["name"],
                    "relationship": kind,
                    "evidence": rel.get("evidence") or "",
                    "data_source": rel.get("data_source") or "demo",
                    "layer": rel.get("layer") or "stated",
                    "origin": rel.get("origin") or "",
                }
            )

    # ---- construction -------------------------------------------------
    @classmethod
    def load(cls, path: Path = SEED_GRAPH_PATH, overlay: dict | None = None) -> "LocalGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entities = list(data.get("entities", []))
        relationships = list(data.get("relationships", []))
        if overlay:
            entities += overlay.get("entities", [])
            relationships += overlay.get("relationships", [])
        graph = cls(entities, relationships)
        graph.ladders = list(data.get("ladders", []))
        return graph

    # ---- queries ------------------------------------------------------
    def get(self, name: str) -> dict | None:
        return self._by_key.get(normalize_name(name))

    def find(self, key: str) -> dict | None:
        """Look an entity up by slug (preferred) or by name."""
        slug = slugify(key)
        for item in self.entities:
            if slugify(item["name"]) == slug:
                return item
        return self.get(key)

    def tag_counts(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        for item in self.entities:
            for tag in item["tags"]:
                counts[tag] = counts.get(tag, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def names(self) -> list[str]:
        return sorted(e["name"] for e in self.entities)

    def search(self, query: str) -> list[dict]:
        """Exact match first, then name/tag/description substring matches."""
        key = normalize_name(query)
        if not key:
            return []
        exact = self._by_key.get(key)
        hits = [exact] if exact else []
        for item in self.entities:
            if item is exact:
                continue
            haystack = " ".join([item["name"], " ".join(item["tags"]), item["description"]]).lower()
            if key in haystack:
                hits.append(item)
        return hits

    def list_entities(
        self,
        statuses: list[str] | None = None,
        categories: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> list[dict]:
        out = []
        for item in self.entities:
            if statuses and item["status"] not in statuses:
                continue
            if categories and item["category"] not in categories:
                continue
            if tags and not set(tags) & set(item["tags"]):
                continue
            out.append(item)
        return sorted(out, key=lambda x: x["name"])

    def all_tags(self) -> list[str]:
        return sorted({t for e in self.entities for t in e["tags"]})

    def connections(self, name: str) -> list[dict]:
        key = normalize_name(name)
        rows = []
        for rel in self.relationships:
            if normalize_name(rel["source"]) == key:
                rows.append({**rel, "other_name": rel["target"], "direction": "outgoing"})
            elif normalize_name(rel["target"]) == key:
                rows.append({**rel, "other_name": rel["source"], "direction": "incoming"})
        return sorted(rows, key=lambda r: (r["relationship"], r["other_name"]))

    def neighborhood(self, name: str, hops: int = 1) -> tuple[list[dict], list[dict]]:
        start = self.get(name)
        if start is None:
            return [], []
        keep = {normalize_name(start["name"])}
        frontier = set(keep)
        for _ in range(max(hops, 0)):
            nxt = set()
            for rel in self.relationships:
                s, t = normalize_name(rel["source"]), normalize_name(rel["target"])
                if s in frontier:
                    nxt.add(t)
                if t in frontier:
                    nxt.add(s)
            keep |= nxt
            frontier = nxt
        nodes = [self._by_key[k] for k in keep]
        edges = [
            r for r in self.relationships
            if normalize_name(r["source"]) in keep and normalize_name(r["target"]) in keep
        ]
        return nodes, edges

    def stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        by_category: dict[str, int] = {}
        for item in self.entities:
            by_category[item["category"]] = by_category.get(item["category"], 0) + 1
            if item["status"]:
                by_status[item["status"]] = by_status.get(item["status"], 0) + 1
        by_rel: dict[str, int] = {}
        for rel in self.relationships:
            by_rel[rel["relationship"]] = by_rel.get(rel["relationship"], 0) + 1
        return {
            "entities": len(self.entities),
            "relationships": len(self.relationships),
            "by_status": by_status,
            "by_category": by_category,
            "by_relationship": by_rel,
            "session_added": sum(1 for e in self.entities if e["data_source"] == "session"),
        }


_REL_LABEL = {
    "IMPLIES": "implies",
    "SPECIAL_CASE_OF": "kind of",
    "EQUIVALENT_TO": "equivalent to",
    "HAS_PROPERTY": "has property",
    "SHARES_PROPERTIES_WITH": "shares properties with",
    "PROVES": "proves",
    "PROGRESS_ON": "progress on",
    "BUILDS_ON": "builds on",
    "VERIFIES": "checks by computer",
    "FORMALIZES": "formalizes in Lean",
    "RELATED_TO": "related to",
}


def to_dot(nodes: list[dict], edges: list[dict], focus: str | None = None) -> str:
    """Graphviz DOT for st.graphviz_chart.

    Node colour encodes problem status (properties are blue ovals). Edges the software
    inferred rather than read from the text are drawn thick, red and dashed.
    """
    colours = {"open": "#fde68a", "progress": "#fed7aa", "reported": "#ddd6fe", "verified": "#99f6e4", "solved": "#bbf7d0", "disproved": "#fecaca", "": "#e5e7eb"}

    def esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')

    lines = [
        "digraph G {",
        'rankdir=LR; bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#6b7280"];',
        'edge [fontname="Helvetica", fontsize=9, color="#6b7280"];',
    ]
    focus_key = normalize_name(focus or "")
    for node in nodes:
        attrs = []
        if node.get("category") == "Property":
            attrs.append('shape=ellipse, style="filled", fillcolor="#dbeafe"')
        elif node.get("category") == "Paper":
            attrs.append('shape=note, style="filled", fillcolor="#f5f3ff"')
        else:
            attrs.append(f'fillcolor="{colours.get(node.get("status", ""), colours[""])}"')
        if normalize_name(node["name"]) == focus_key:
            attrs.append('penwidth=2.5, color="#111827"')
        short = textwrap.fill(node["name"], 24) if len(node["name"]) > 24 else node["name"]
        label_text = esc(short).replace("\n", "\\n")
        attrs.append(f'label="{label_text}"')
        lines.append(f'"{esc(node["name"])}" [{", ".join(attrs)}];')
    for edge in edges:
        rel = edge["relationship"]
        inferred = edge.get("layer") == "inferred"
        style = "dashed" if rel == "SPECIAL_CASE_OF" or inferred else "solid"
        label = _REL_LABEL.get(rel, rel.replace("_", " ").lower())
        attrs = [f'label="{"NEW: " if inferred else ""}{label}"', f"style={style}"]
        if inferred:
            attrs += ['color="#dc2626"', 'fontcolor="#dc2626"', "penwidth=2.2"]
        if rel in ("EQUIVALENT_TO", "SHARES_PROPERTIES_WITH"):
            attrs.append("dir=both")
        lines.append(f'"{esc(edge["source"])}" -> "{esc(edge["target"])}" [{", ".join(attrs)}];')
    lines.append("}")
    return "\n".join(lines)
