"""Build data/seed_graph.json, the zero-setup demo graph used when Neo4j is not configured.

The file combines three layers:
  1. data/curated_problems.json  - a small hand-curated set of well-known problems.
  2. data/recent_papers.json     - 2024-2026 results, summarised by hand, with source links.
  3. Concepts and links extracted from the definitions in the MIT OCW textbook (optional).
Implications derived from layers 1 and 2 are added last.

The PDF is only needed to run this script. The generated JSON is committed so the
deployed app never needs the PDF.

Usage:
    python scripts/build_local_seed.py --pdf demo_source/mit_relations_functions.pdf
    python scripts/build_local_seed.py            # without the textbook layer
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import SEED_GRAPH_PATH
from src.definitions import build_graph, extract_definitions
from src.local_store import LocalGraph
from src.problem_inference import derive_implications
from src.text_utils import normalize_name


_BAD_GLYPHS = set("⇤✓✏⇥⇢⌅⌘Œç\uf8ff\x00")


def clean_description(text: str) -> str:
    """Return '' for sentences that still contain undecoded math glyphs."""
    text = unicodedata.normalize("NFC", text or "").strip()
    if not text or any(ch in _BAD_GLYPHS for ch in text) or text.lower().startswith("so in general"):
        return ""
    return text


def definitions_layer(pdf_path: Path, min_component: int = 3) -> tuple[list[dict], list[dict]]:
    """Concept graph from the definitions in the WHOLE book, including inferred links.

    Only connected components with at least `min_component` nodes are kept, which drops
    isolated one-off definitions (a poker hand, a single graph term) and keeps the
    clusters where connections and inferences actually appear.
    """
    from src.document_parser import extract_pdf

    doc = extract_pdf(pdf_path.name, pdf_path.read_bytes())
    graph = build_graph(extract_definitions(doc.paragraphs, getattr(doc, "paragraph_pages", None)))

    adjacency: dict[str, set[str]] = {n: set() for n in graph.nodes}
    for e in graph.edges:
        adjacency[e.source].add(e.target)
        adjacency[e.target].add(e.source)
    keep: set[str] = set()
    seen: set[str] = set()
    for start in adjacency:
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            n = stack.pop()
            if n in comp:
                continue
            comp.add(n)
            stack.extend(adjacency[n] - comp)
        seen |= comp
        if len(comp) >= min_component:
            keep |= comp

    meta = {"source_title": "Mathematics for Computer Science (definitions, whole book)",
            "data_source": "demo"}
    entities = []
    for name in sorted(keep):
        d = graph.definitions.get(name)
        kind = graph.nodes[name]
        entities.append({
            "name": name.title() if name.islower() else name,
            "category": kind,
            "description": clean_description(d.evidence) if d else "",
            "status": "",
            "tags": ["definition", "extracted from MIT OCW 6.042J"],
            "credit": "",
            **meta,
        })

    def label(n: str) -> str:
        return n.title() if n.islower() else n

    relationships = [
        {
            "source": label(e.source), "target": label(e.target), "relationship": e.relationship,
            "evidence": e.evidence, "layer": e.layer, "data_source": "demo", "status": "approved",
        }
        for e in graph.edges if e.source in keep and e.target in keep
    ]
    return entities, relationships


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", help="Full MIT OCW textbook PDF (optional).")
    args = parser.parse_args()

    curated = json.loads((ROOT / "data" / "curated_problems.json").read_text(encoding="utf-8"))
    entities = list(curated["entities"])
    relationships = list(curated["relationships"])

    # recent papers (2024-2026): hand-written summaries of public abstracts, each with a source URL
    recent = json.loads((ROOT / "data" / "recent_papers.json").read_text(encoding="utf-8"))
    entities += recent["entities"]
    relationships += recent["relationships"]
    ladders = recent.get("ladders", [])

    if args.pdf:
        e1, r1 = definitions_layer(Path(args.pdf))
        entities += e1
        relationships += r1
        print(f"Definitions layer: {len(e1)} nodes, {len(r1)} edges "
              f"({sum(r['layer'] == 'inferred' for r in r1)} inferred)")

    unique, seen_names = [], set()
    for item in entities:  # first record wins, so curated records beat extracted ones
        key = normalize_name(item["name"])
        if key not in seen_names:
            seen_names.add(key)
            unique.append(item)
    entities = unique

    # Links derived by chaining stated implications (e.g. RH => Lindelof => Density Hypothesis).
    # They are written with layer="inferred" so the app draws them as software-derived suggestions.
    derived = derive_implications(LocalGraph(entities, relationships))
    for item in derived:
        item.pop("chain", None)
        item.pop("uses_recent", None)
    relationships += derived
    print(f"Problem graph: {len(derived)} derived implications")

    SEED_GRAPH_PATH.write_text(
        json.dumps({"entities": entities, "relationships": relationships, "ladders": ladders}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {SEED_GRAPH_PATH}: {len(entities)} entities, {len(relationships)} relationships")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
