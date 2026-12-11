"""Streamlit entry point for the Mathematics Knowledge Graph MVP."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src.config import APP_ROOT, MAX_UPLOAD_BYTES
from src.local_store import STATUS_LABELS, LocalGraph, slugify, to_dot
from src.problem_inference import conditional_statuses, what_follows
from src.ui_local import (
    PAGES, interactive_graph, lean_text, render_data, render_frontier, render_home, render_tags, status_md,
)
from src.definitions import build_graph, extract_definitions
from src.document_parser import extract_document
from src.exporter import build_export
from src.relationships import combine_entity_names, extract_relationship_candidates
from src.review import render_review_table
from src.text_utils import normalize_name
from src.textrank_extractor import (
    extract_textrank_phrases,
    find_context_evidence,
    find_mention_evidence,
    find_related_context_evidence,
)


st.set_page_config(
    page_title="Mathematical Knowledge Graph",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_local_graph() -> LocalGraph:
    """Seed graph plus whatever this visitor approved in this browser session."""
    return LocalGraph.load(overlay=st.session_state.get("session_graph"))


def _open_entity(name: str) -> None:
    st.query_params["p"] = slugify(name)
    st.rerun()



def _label(name: str) -> str:
    return name.title() if name.islower() else name


def render_inferred_cards(edges: list[dict]) -> None:
    """List links the software derived (not stated in the text), each with its reasoning."""
    inferred = [e for e in edges if e.get("layer") == "inferred" and e.get("status") != "rejected"]
    if not inferred:
        st.caption("No new connections could be derived from the definitions in this document.")
        return
    for edge in inferred:
        verb = {
            "SPECIAL_CASE_OF": "is a kind of",
            "HAS_PROPERTY": "has the property",
            "SHARES_PROPERTIES_WITH": "shares a hidden concept with",
        }.get(edge["relationship"], edge["relationship"].lower())
        with st.container(border=True):
            st.markdown(f"**{edge['source']}** {verb} **{edge['target']}**")
            st.caption(edge.get("evidence", ""))


def render_definition_map(entities: list[dict], relationships: list[dict]) -> None:
    edges = [r for r in relationships if r.get("layer") and r.get("status") != "rejected"]
    if not edges:
        return
    used = {e["source"] for e in edges} | {e["target"] for e in edges}
    category = {e["name"]: e.get("category", "Concept") for e in entities}
    nodes = [{"name": n, "category": category.get(n, "Concept"), "status": ""} for n in sorted(used)]
    st.subheader("Concept map from this document")
    st.graphviz_chart(to_dot(nodes, edges), width="stretch")
    st.caption(
        "Grey = concept, blue oval = property. Dashed grey = “is a kind of”. "
        "**Thick red dashed = a link the software derived; the document never states it.**"
    )
    st.subheader("New connections found")
    render_inferred_cards(edges)


def render_entity(graph: LocalGraph, name: str) -> None:
    entity = graph.find(name)
    if entity is None:
        st.warning(f"No entity named “{name}” in this graph.")
        if st.button("← Back to all problems"):
            st.query_params.clear()
            st.rerun()
        return

    if st.button("← Back to all problems"):
        st.query_params.clear()
        st.rerun()

    st.title(entity["name"])
    header = [entity["category"]]
    if entity["status"]:
        header.append(status_md(entity["status"]))
    if entity["data_source"] == "session":
        header.append("added by you this session")
    st.markdown(" · ".join(header))

    if entity["description"]:
        st.markdown("##### Statement" if entity["category"] in {"Theorem", "Conjecture"} else "##### Description")
        text = entity["description"]
        if "$" not in text:  # extracted plain text: stop markdown reading _ and * as emphasis
            text = text.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")
        st.info(text)
    if entity["category"] == "Paper":
        st.caption(f"{entity['authors']} · {entity['date']} · review status: **{entity['review']}**")
        if entity["url"]:
            st.markdown(f"[Read the source]({entity['url']})")
    if entity["credit"]:
        st.caption(f"Credit / history: {entity['credit']}")
    if entity["status"]:
        note = f" ({entity['lean_note']})" if entity.get("lean_note") else ""
        st.caption(f"{lean_text(entity)}{note}")
    if entity["tags"]:
        st.caption("Tags: " + " · ".join(entity["tags"]))
    if entity["source_title"]:
        st.caption(f"Source: {entity['source_title']}")

    connections = graph.connections(entity["name"])
    st.subheader("Connections")
    if not connections:
        st.caption("No relationships are recorded for this entity yet.")
        return

    labels = {
        ("IMPLIES", "outgoing"): "implies",
        ("IMPLIES", "incoming"): "is implied by",
        ("SPECIAL_CASE_OF", "outgoing"): "is a special case of",
        ("SPECIAL_CASE_OF", "incoming"): "has special case",
        ("EQUIVALENT_TO", "outgoing"): "is equivalent to",
        ("EQUIVALENT_TO", "incoming"): "is equivalent to",
        ("HAS_PROPERTY", "outgoing"): "has property",
        ("HAS_PROPERTY", "incoming"): "is a property of",
        ("SHARES_PROPERTIES_WITH", "outgoing"): "shares a hidden concept with",
        ("SHARES_PROPERTIES_WITH", "incoming"): "shares a hidden concept with",
        ("PROVES", "outgoing"): "proves",
        ("PROVES", "incoming"): "is proved in",
        ("PROGRESS_ON", "outgoing"): "reports progress on",
        ("PROGRESS_ON", "incoming"): "has progress reported in",
        ("BUILDS_ON", "outgoing"): "builds on",
        ("BUILDS_ON", "incoming"): "is built upon by",
        ("VERIFIES", "outgoing"): "checks by computer",
        ("VERIFIES", "incoming"): "is checked by computer in",
        ("FORMALIZES", "outgoing"): "formalizes in Lean",
        ("FORMALIZES", "incoming"): "is formalized in Lean by",
        ("RELATED_TO", "outgoing"): "is related to",
        ("RELATED_TO", "incoming"): "is related to",
    }
    for index, conn in enumerate(connections):
        verb = labels.get((conn["relationship"], conn["direction"]), conn["relationship"].replace("_", " ").lower())
        col_a, col_b = st.columns([6, 5])
        with col_a:
            star = "★ NEW · " if conn.get("layer") == "inferred" else ""
            if st.button(f"{star}{verb} → {conn['other_name']}", key=f"conn_{index}", width="stretch"):
                _open_entity(conn["other_name"])
        with col_b:
            if conn.get("evidence"):
                st.caption(conn["evidence"])

    follows = what_follows(graph, entity["name"])
    if follows["if_true"] or follows["if_false"]:
        with st.expander("What follows if this is true or false"):
            if follows["if_true"]:
                st.markdown("**If it is true, then:**")
                for row in follows["if_true"]:
                    st.markdown(f"- {' ⇒ '.join(row['chain'])}  \n  recorded status: {STATUS_LABELS.get(row['status'], row['status'])}")
            if follows["if_false"]:
                st.markdown("**If it is false, then these fail too:**")
                for row in follows["if_false"]:
                    st.markdown(f"- {' ⇒ '.join(row['chain'])}  \n  recorded status: {STATUS_LABELS.get(row['status'], row['status'])}")
            st.caption("Computed by following stated implications. Conditional, not a proof.")
    for row in conditional_statuses(graph):
        if row["target"] == entity["name"]:
            st.info(f"Status implied by the graph: this **{'holds' if row['effect'] == 'holds' else 'fails'}** if "
                    f"**{row['because']}** holds ({row['tier_text']}). Chain: {' ⇒ '.join(row['chain'])}")

    st.subheader("Neighbourhood")
    hops = st.radio("Distance", [1, 2], horizontal=True, format_func=lambda h: f"{h} hop{'s' if h > 1 else ''}")
    nodes, edges = graph.neighborhood(entity["name"], hops=hops)
    st.graphviz_chart(to_dot(nodes, edges, focus=entity["name"]), width="stretch")
    st.caption("Yellow = open · orange = progress · violet = preprint claim · teal = machine-verified · green = solved · red = disproved · grey = concept · note shape = paper. Dashed = special case or derived, solid = stated.")


def render_browse(graph: LocalGraph) -> None:
    entity_param = st.query_params.get("p") or st.query_params.get("entity")
    if entity_param:
        render_entity(graph, str(entity_param))
        return

    stats = graph.stats()
    st.title("Browse")
    st.write(
        "A small, MathDB-style database: statements of theorems, conjectures and concepts, "
        "their status, and the logical links between them. Search, filter, open a problem, "
        "and follow its implications."
    )
    inferred_count = sum(1 for r in graph.relationships if r["layer"] == "inferred")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Entities", stats["entities"])
    c2.metric("Relationships", stats["relationships"])
    c3.metric("Derived by software", inferred_count)
    c4.metric("Open problems", stats["by_status"].get("open", 0) + stats["by_status"].get("progress", 0))
    c5.metric("Resolved", stats["by_status"].get("solved", 0) + stats["by_status"].get("disproved", 0))
    if stats["session_added"]:
        st.success(f"{stats['session_added']} entities you approved are included in this session's view.")

    query = st.text_input("Search names, tags and statements", placeholder="e.g. prime, Millennium, Riemann")
    f1, f2, f3 = st.columns(3)
    statuses = f1.multiselect("Status", list(STATUS_LABELS), format_func=lambda v: STATUS_LABELS[v], key="f_status")
    categories = f2.multiselect("Type", sorted({e["category"] for e in graph.entities}), key="f_cat")
    tags = f3.multiselect("Tag", graph.all_tags(), key="f_tags")

    pool = graph.search(query) if query.strip() else graph.entities
    allowed = {e["name"] for e in graph.list_entities(statuses or None, categories or None, tags or None)}
    rows = [e for e in pool if e["name"] in allowed]
    rows.sort(key=lambda e: (e["status"] not in ("open", "progress"), e["name"]) if not query.strip() else 0)

    st.caption(f"{len(rows)} result{'s' if len(rows) != 1 else ''} — select a row to open it.")
    if not rows:
        st.info("Nothing matches. Clear a filter or try another search.")
        return
    frame = pd.DataFrame(
        {
            "Name": [e["name"] for e in rows],
            "Type": [e["category"] for e in rows],
            "Status": [STATUS_LABELS.get(e["status"], "—") for e in rows],
            "Lean": [e["lean"] or "—" for e in rows],
            "Tags": [", ".join(e["tags"]) for e in rows],
        }
    )
    event = st.dataframe(
        frame, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="browse_table"
    )
    selected = event.selection.rows if event and event.selection else []
    if selected:
        _open_entity(rows[selected[0]]["name"])


def render_graph(graph: LocalGraph) -> None:
    st.title("Graph")
    concept_names = {e["name"] for e in graph.entities if "definition" in e["tags"] or e["category"] == "Property"}
    problem_names = {e["name"] for e in graph.entities if e["status"]}
    static = st.checkbox("Static image", value=False, help="Use a plain picture instead of the interactive graph.")

    def subgraph(names: set[str]) -> tuple[list[dict], list[dict]]:
        edges = [r for r in graph.relationships if r["source"] in names and r["target"] in names]
        used = {r["source"] for r in edges} | {r["target"] for r in edges}
        return [e for e in graph.entities if e["name"] in used], edges

    def draw(nodes: list[dict], edges: list[dict]) -> None:
        if static:
            st.graphviz_chart(to_dot(nodes, edges), width="stretch")
        else:
            interactive_graph(nodes, edges)

    tab_concepts, tab_problems = st.tabs(["Concepts and definitions", "Famous problems"])
    with tab_concepts:
        st.write(
            "Concepts extracted from the definitions in a textbook, linked by “kind of” and “has property”. "
            "**Red dashed edges are connections the software derived**: no single sentence in the book states them."
        )
        show_props = st.checkbox("Show properties", value=True)
        nodes, edges = subgraph(concept_names)
        if not show_props:
            nodes = [n for n in nodes if n["category"] != "Property"]
            kept = {n["name"] for n in nodes}
            edges = [e for e in edges if e["source"] in kept and e["target"] in kept]
        draw(nodes, edges)
        st.caption("Grey = concept, blue oval = property, dashed = kind of, thick red dashed = derived by software.")
        st.subheader("Connections found by reasoning over the graph")
        render_inferred_cards([{**e, "status": "pending"} for e in subgraph(concept_names)[1]])
        with st.expander("How these are derived"):
            st.markdown(
                "- **Chain:** if A is a kind of B and B is a kind of C, then A is a kind of C.\n"
                "- **Property comparison:** if A has every property of B and more, and both are kinds of the same thing, A is a kind of B.\n"
                "- **Shared properties:** two concepts that each have the same two or more properties, "
                "but neither contains the other, point to a concept the text never names.\n"
                "- **Common to all kinds:** a property that every known kind of a concept has is attached to the concept, "
                "and passes down to its other kinds.\n\n"
                "These rules are only as good as the definitions they start from. Each result is a suggestion with its reasoning shown, for a person to check."
            )
    with tab_problems:
        st.write("Implications and special cases between well-known problems, colour-coded by status.")
        f1, f2 = st.columns(2)
        wanted = f1.multiselect("Status", list(STATUS_LABELS), format_func=lambda v: STATUS_LABELS[v], key="g_status")
        wanted_tags = f2.multiselect("Tag", sorted({t for e in graph.entities if e["status"] for t in e["tags"]}), key="g_tags")
        names = {
            e["name"] for e in graph.entities
            if e["name"] in problem_names
            and (not wanted or e["status"] in wanted)
            and (not wanted_tags or set(wanted_tags) & set(e["tags"]))
        }
        nodes, edges = subgraph(names)
        if nodes:
            draw(nodes, edges)
        else:
            st.info("No linked problems match these filters.")
        st.caption("Yellow = open, orange = open with progress, violet = preprint claim, teal = machine-verified, green = solved, red = disproved. Dashed = special case, red dashed = derived.")
    with st.expander("All relationships and their justification"):
        st.dataframe(
            pd.DataFrame(graph.relationships)[["source", "relationship", "target", "layer", "evidence"]],
            hide_index=True,
            width="stretch",
        )


def _make_entity_candidate(
    name: str,
    category: str,
    description: str,
    metadata: dict,
) -> dict:
    return {
        "name": name.strip(),
        "category": category,
        "description": description.strip(),
        "status": "pending",
        "selected": False,
        **metadata,
    }


def _add_unique_candidate(items: list[dict], seen: set[str], candidate: dict) -> None:
    key = normalize_name(candidate.get("name", ""))
    if not key or key in seen:
        return
    seen.add(key)
    items.append(candidate)


def _extract_candidates(document, local_names: list[str]) -> tuple[list[dict], list[dict], list[str]]:
    metadata = {
        "source_title": document.source_title,
        "source_url": document.source_url,
        "source_author": document.source_author,
        "source_year": document.source_year,
    }
    warnings = list(document.warnings)
    existing_names = list(local_names)
    entity_candidates: list[dict] = []
    # The bundled graph is read-only, so nothing is suppressed: the visitor sees the full extraction.
    seen: set[str] = set()

    # Definition-based concepts and links (stated, lexical, and inferred).
    paragraph_pages = getattr(document, "paragraph_pages", None)
    dgraph = build_graph(extract_definitions(document.paragraphs, paragraph_pages))
    for node, kind in dgraph.nodes.items():
        definition = dgraph.definitions.get(node)
        candidate = _make_entity_candidate(
            _label(node), kind, definition.evidence if definition else "", metadata
        )
        candidate["source_page"] = definition.page if definition else None
        candidate["mention_context"] = ""
        candidate["has_definition"] = bool(definition)
        _add_unique_candidate(entity_candidates, seen, candidate)
    definition_relationships = [
        {
            "source": _label(e.source),
            "relationship": e.relationship,
            "target": _label(e.target),
            "evidence": e.evidence,
            "layer": e.layer,
            "source_page": e.page,
            "status": "pending",
            "selected": False,
            **metadata,
        }
        for e in dgraph.edges
    ]

    # TextRank: exactly the ten highest-ranked candidate phrases per document.
    terms = extract_textrank_phrases(document.text, limit=10)
    for term in terms:
        phrase = str(term["phrase"])
        definition_evidence = find_context_evidence(
            document.paragraphs,
            phrase,
            getattr(document, "paragraph_pages", None),
        )
        mention_evidence = find_mention_evidence(
            document.paragraphs,
            phrase,
            getattr(document, "paragraph_pages", None),
        )
        related_evidence = find_related_context_evidence(
            document.paragraphs,
            phrase,
            getattr(document, "paragraph_pages", None),
        )
        candidate = _make_entity_candidate(
            phrase,
            "Concept",
            str(definition_evidence.get("sentence") or ""),
            metadata,
        )
        candidate["source_page"] = (
            definition_evidence.get("page")
            if definition_evidence.get("page") is not None
            else mention_evidence.get("page")
        )
        candidate["mention_context"] = str(mention_evidence.get("sentence") or "")
        candidate["has_definition"] = bool(definition_evidence.get("sentence"))
        candidate["related_definition_term"] = str(related_evidence.get("term") or "")
        candidate["related_definition_evidence"] = str(related_evidence.get("sentence") or "")
        candidate["related_definition_page"] = related_evidence.get("page")
        _add_unique_candidate(entity_candidates, seen, candidate)

    # Relationship endpoints can be concepts found in this document, names already in the
    # bundled graph, or one of each.
    document_entity_names = [
        str(item.get("name", "")).strip()
        for item in entity_candidates
        if str(item.get("name", "")).strip()
    ]
    relationship_entity_names = combine_entity_names(existing_names, document_entity_names)
    relationship_candidates: list[dict] = []
    if relationship_entity_names:
        relationship_candidates = extract_relationship_candidates(
            document.paragraphs,
            relationship_entity_names,
            metadata,
        )
    have = {(r["source"].lower(), r["relationship"], r["target"].lower()) for r in definition_relationships}
    relationship_candidates = definition_relationships + [
        r for r in relationship_candidates
        if (str(r.get("source", "")).lower(), r.get("relationship"), str(r.get("target", "")).lower()) not in have
    ]

    return entity_candidates, relationship_candidates, warnings


def _reset_processing_state() -> None:
    for key in (
        "mwp_document_metadata",
        "mwp_entity_candidates",
        "mwp_relationship_candidates",
        "mwp_processing_warnings",
        "mwp_export_bytes",
        "mwp_finished",
        "mwp_empty_review_ready",
        "mwp_processing_ended",
        "mwp_uploaded_filename",
    ):
        st.session_state.pop(key, None)
    st.session_state.pop("document_uploader", None)
    st.rerun()



def _process_document(filename: str, data: bytes) -> None:
    with st.spinner("Reading the document and extracting candidates..."):
        try:
            document = extract_document(filename, data)
            if not document.paragraphs:
                raise ValueError("Unable to extract readable text from this document.")
            entities, relationships, warnings = _extract_candidates(document, get_local_graph().names())
        except Exception as exc:
            st.error(str(exc))
            return
    st.session_state["mwp_document_metadata"] = {
        "source_title": document.source_title,
        "source_url": document.source_url,
        "source_author": document.source_author,
        "source_year": document.source_year,
    }
    st.session_state["mwp_entity_candidates"] = entities
    st.session_state["mwp_relationship_candidates"] = relationships
    st.session_state["mwp_processing_warnings"] = warnings
    st.session_state["mwp_uploaded_filename"] = filename
    st.session_state["mwp_empty_review_ready"] = False
    st.rerun()


def render_document_processor() -> None:
    st.title("Process one mathematical document")
    st.write("Upload one PDF or HTML document (maximum 5 MB). It will be processed locally by this app session.")

    if st.session_state.get("mwp_finished"):
        st.success("Document processing completed. Your JSON export is ready.")
        st.download_button(
            "Download reviewed results (JSON)",
            data=st.session_state["mwp_export_bytes"],
            file_name=f"{st.session_state['mwp_document_metadata']['source_title']}_review.json",
            mime="application/json",
            key="final_json_download",
        )
        entities = st.session_state.get("mwp_entity_candidates", [])
        approved = [e for e in entities if e.get("status") == "approved"]
        st.caption(
            "Visitors cannot write to the shared graph. In this demo you can add your approved "
            "items to **your own session's** view of the graph, then open them on the Browse page."
        )
        if st.button(f"Add {len(approved)} approved entit{'y' if len(approved) == 1 else 'ies'} to my session graph", disabled=not approved):
            overlay = st.session_state.setdefault("session_graph", {"entities": [], "relationships": []})
            title = st.session_state["mwp_document_metadata"].get("source_title", "uploaded document")
            for item in approved:
                overlay["entities"].append(
                    {
                        "name": item["name"],
                        "category": item.get("category") or "Concept",
                        "description": item.get("description") or "",
                        "tags": ["added this session"],
                        "data_source": "session",
                        "source_title": title,
                    }
                )
            for rel in st.session_state.get("mwp_relationship_candidates", []):
                if rel.get("status") == "approved":
                    overlay["relationships"].append(
                        {
                            "source": rel["source"],
                            "target": rel["target"],
                            "relationship": rel["relationship"],
                            "evidence": rel.get("evidence", ""),
                            "data_source": "session",
                        }
                    )
            st.success("Added. Open the Browse page to see them.")
        if st.button("Start a new document"):
            _reset_processing_state()
        return

    if st.session_state.get("mwp_processing_ended"):
        st.info("This document-processing session has ended. Upload a new document to begin again.")
        if st.button("Upload a new document"):
            _reset_processing_state()
        return

    if "mwp_entity_candidates" not in st.session_state:
        uploaded = st.file_uploader(
            "Choose a PDF or HTML file",
            type=["pdf", "html", "htm"],
            accept_multiple_files=False,
            key="document_uploader",
        )
        if uploaded is not None:
            if uploaded.size > MAX_UPLOAD_BYTES:
                st.error("File size exceeds the 5 MB limit. Please upload a smaller document.")
            elif st.button("Extract candidates", type="primary"):
                _process_document(uploaded.name, uploaded.getvalue())
        sample_path = APP_ROOT / "demo_source" / "sample_definitions.txt"
        if sample_path.exists():
            st.markdown("**No file handy?**")
            st.caption("Try a short excerpt of definitions from the MIT textbook (a few sentences about relations and graphs).")
            if st.button("Run the built-in sample"):
                text = sample_path.read_text(encoding="utf-8")
                body = "".join(f"<p>{html.escape(part)}</p>" for part in text.split("\n\n") if part.strip())
                page = (
                    "<html><head><title>MIT 6.042J definitions (sample excerpt)</title>"
                    '<meta name="author" content="Lehman, Leighton, Meyer"></head><body>' + body + "</body></html>"
                )
                _process_document("sample_definitions.html", page.encode("utf-8"))
        return

    metadata = st.session_state["mwp_document_metadata"]
    st.caption(f"Document: {metadata['source_title']}")
    for warning in st.session_state.get("mwp_processing_warnings", []):
        st.warning(warning)

    entities = st.session_state["mwp_entity_candidates"]
    relationships = st.session_state["mwp_relationship_candidates"]
    if not entities and not relationships and not st.session_state.get("mwp_empty_review_ready"):
        st.warning("No mathematical entities, theorems or proofs were detected in this document.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Continue with empty review", type="primary"):
                st.session_state["mwp_empty_review_ready"] = True
                st.rerun()
        with col2:
            if st.button("End processing"):
                st.session_state["mwp_processing_ended"] = True
                st.rerun()
        return

    render_definition_map(entities, relationships)
    st.divider()
    st.subheader("Entity candidates")
    if entities:
        render_review_table(entities, "entity_review", "entity")
    else:
        st.info("No entity candidates were detected.")

    st.divider()
    st.subheader("Relationship candidates")
    if relationships:
        render_review_table(relationships, "relationship_review", "relationship")
    else:
        st.info(
            "No unambiguous relationships were found using the currently supported "
            "explicit relationship patterns."
        )

    st.divider()
    if st.button("Finish review and prepare JSON export", type="primary"):
        st.session_state["mwp_export_bytes"] = build_export(
            entities,
            relationships,
            metadata,
        )
        st.session_state["mwp_finished"] = True
        st.rerun()


def render_about() -> None:
    st.title("About this demo")
    st.write(
        "This is a small prototype inspired by [MathDB](https://mathdb.com/), a community database of "
        "mathematical concepts, theorems, conjectures and open problems with a knowledge graph. "
        "It explores the first of the three directions in the SURF project, the knowledge graph: "
        "storing problems with a status, recording implications and special-case links, and "
        "proposing new entities and links from documents for human review."
    )
    st.markdown(
        "**What is implemented**\n"
        "- Browse, search and filter problems by status, type and tag; open a problem to see its statement and connections.\n"
        "- Graph view of implications and special cases, colour-coded by status.\n"
        "- **Definition graph with derived links:** formal definitions in a document (for example \u201ca relation that is "
        "transitive and irreflexive is called a strict partial order\u201d) become concepts, properties and \u201ckind of\u201d links. "
        "A reasoning step then derives links the text never states, each shown with its reasoning, for a person to check.\n"
        "- Upload one PDF/HTML document: a TextRank extractor proposes concepts with a definition sentence, and a "
        "conservative rule-based extractor proposes relationships with the source sentence as evidence. Every item is "
        "pending until a human approves it; the result exports as JSON."
    )
    st.markdown(
        "**What is not implemented**\n"
        "- Lean formalization and automated verification. Lean status is only recorded as a field, not checked here.\n"
        "- An LLM benchmark for research-level mathematics.\n"
        "- Accounts, discussion, or persistent community contributions. The graph here has about 70 entities, not 100,000.\n"
        "- Relationship extraction is rule-based and finds few links; it cannot judge whether a stated claim is true."
    )
    st.markdown(
        "**Data.** The problem layer is a small hand-curated set of well-known statements, so check it before relying on it. "
        "The Frontier page adds 2024–2026 papers summarised by hand from public abstracts. Several are unrefereed preprints or "
        "machine-checked claims awaiting human review, and everything derived from them is conditional. "
        "The concept layer is extracted from selected sections of *Mathematics for Computer Science* "
        "(Lehman, Leighton, Meyer; MIT OCW 6.042J, CC BY-NC-SA)."
    )
    st.caption("Data: a bundled, read-only JSON graph.")
    st.markdown("Extraction research model: [MM Extraction](https://github.com/mv96/mm_extraction)")


def main() -> None:
    st.sidebar.title("Math Knowledge Graph")
    st.sidebar.caption("Mini MathDB prototype")
    if st.session_state.get("nav") not in PAGES:
        # a shared link such as ?p=riemann-hypothesis opens the problem page directly
        has_link = bool(st.query_params.get("p") or st.query_params.get("entity"))
        st.session_state["nav"] = "Browse" if has_link else "Home"
    page = st.sidebar.radio("Go to", PAGES, key="nav")

    if page == "Home":
        render_home(get_local_graph())
    elif page == "Browse":
        render_browse(get_local_graph())
    elif page == "Graph":
        render_graph(get_local_graph())
    elif page == "Frontier":
        render_frontier(get_local_graph())
    elif page == "Tags":
        render_tags(get_local_graph())
    elif page == "Data":
        render_data(get_local_graph())
    elif page == "Process a document":
        render_document_processor()
    else:
        render_about()


if __name__ == "__main__":
    main()
