"""Pages of the local (no-database) demo: home, interactive graph, tags, data downloads."""

from __future__ import annotations

import json
import textwrap

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.local_store import STATUS_LABELS, LocalGraph, slugify, to_dot
from src.problem_inference import bridges, conditional_statuses, derive_implications, ladder_progress

PAGES = ["Home", "Browse", "Graph", "Frontier", "Tags", "Process a document", "Data", "About"]
STATUS_COLOUR = {"open": "orange", "progress": "orange", "reported": "violet", "verified": "blue", "solved": "green", "disproved": "red"}
FEATURED = [
    "Riemann Hypothesis", "P versus NP", "Goldbach's Conjecture", "Twin Prime Conjecture",
    "Collatz Conjecture", "Fermat's Last Theorem", "Poincaré Conjecture", "Four Color Theorem",
]
VIS_COLOURS = {"open": "#fde68a", "progress": "#fed7aa", "reported": "#ddd6fe", "verified": "#99f6e4", "solved": "#bbf7d0", "disproved": "#fecaca", "": "#e5e7eb"}
REL_LABEL = {
    "IMPLIES": "implies", "SPECIAL_CASE_OF": "kind of", "EQUIVALENT_TO": "equivalent to",
    "HAS_PROPERTY": "has property", "SHARES_PROPERTIES_WITH": "shares properties with",
    "PROVES": "proves", "PROGRESS_ON": "progress on", "BUILDS_ON": "builds on",
    "VERIFIES": "checks by computer", "FORMALIZES": "formalizes in Lean", "RELATED_TO": "related to",
}


# ------------------------------------------------------------------ navigation

def go(page: str, entity: str | None = None, tag: str | None = None) -> None:
    """Button callback: switch page, optionally open one entity or pre-filter by a tag."""
    st.session_state["nav"] = page
    st.query_params.clear()
    if entity:
        st.query_params["p"] = slugify(entity)
    if tag:
        st.session_state["f_tags"] = [tag]


def status_md(status: str) -> str:
    return f":{STATUS_COLOUR[status]}[**{STATUS_LABELS.get(status, status)}**]" if status in STATUS_COLOUR else ""


def lean_text(entity: dict) -> str:
    return f"Lean: {entity['lean']}" if entity.get("lean") else "Lean: not recorded"


# ------------------------------------------------------------------------ home

def _card(entity: dict, key: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{entity['name']}**")
        meta = [m for m in (status_md(entity["status"]), entity["category"]) if m]
        st.markdown(" · ".join(meta))
        if entity["description"]:
            st.caption(entity["description"])
        if entity["tags"]:
            st.caption("🏷 " + " · ".join(entity["tags"][:2]))
        st.button("Open →", key=key, on_click=go, args=("Browse", entity["name"]))


def render_home(graph: LocalGraph) -> None:
    stats = graph.stats()
    inferred = [r for r in graph.relationships if r["layer"] == "inferred"]
    st.title(f"Discover {stats['entities']} theorems, conjectures and concepts in mathematics")
    st.write(
        "A small prototype of a mathematical knowledge database: statements, their status, and the "
        "logical links between them, including links the software derives that no single source states."
    )
    b1, b2, _ = st.columns([1.5, 1.2, 2.3])
    b1.button("Explore the database →", type="primary", on_click=go, args=("Browse",))
    b2.button("Knowledge graph →", on_click=go, args=("Graph",))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entities", stats["entities"])
    m2.metric("Links", stats["relationships"])
    m3.metric("Derived by software", len(inferred))
    m4.metric("Open problems", stats["by_status"].get("open", 0) + stats["by_status"].get("progress", 0))

    st.subheader("Featured problems")
    featured = [graph.get(n) for n in FEATURED if graph.get(n)]
    for row in range(0, len(featured), 4):
        cols = st.columns(4)
        for col, entity in zip(cols, featured[row : row + 4]):
            with col:
                _card(entity, f"feat_{slugify(entity['name'])}")

    status_rows = conditional_statuses(graph)
    n_papers = sum(1 for e in graph.entities if e["category"] == "Paper")
    if n_papers:
        with st.container(border=True):
            st.markdown(f"#### From recent research: {n_papers} papers and results, 2024–2026")
            for row in status_rows[:2]:
                st.markdown(
                    f"- **{row['target']}** {'follows' if row['effect'] == 'holds' else 'fails'} if "
                    f"**{row['because']}** holds ({row['tier_text']}). This link is not stated in any one source."
                )
            st.button("See what the recent papers add →", type="primary", on_click=go, args=("Frontier",))

    st.subheader("Latest discoveries")
    st.caption("Connections derived by reasoning over definitions. The source text does not state them directly.")
    if inferred:
        cols = st.columns(min(3, len(inferred)))
        for col, edge in zip(cols, inferred[:3]):
            with col, st.container(border=True):
                verb = REL_LABEL.get(edge["relationship"], edge["relationship"].lower())
                st.markdown(f"**{edge['source']}** {verb} **{edge['target']}**")
                st.caption(edge["evidence"])
        st.button("See them in the graph →", on_click=go, args=("Graph",))

    concepts = [e for e in graph.entities if "definition" in e["tags"] and e["category"] == "Concept"][:4]
    if concepts:
        st.subheader("Concepts from the textbook")
        cols = st.columns(len(concepts))
        for col, entity in zip(cols, concepts):
            with col:
                _card(entity, f"conc_{slugify(entity['name'])}")


# ------------------------------------------------------------------------ tags

def render_tags(graph: LocalGraph) -> None:
    st.title("Tags")
    st.caption("Click a tag to see the matching entries in the database.")
    counts = graph.tag_counts()
    cols = st.columns(3)
    for index, (tag, count) in enumerate(counts):
        with cols[index % 3]:
            st.button(f"{tag} ({count})", key=f"tag_{index}", on_click=go, args=("Browse", None, tag), width="stretch")


# ------------------------------------------------------------------------ data


def render_data(graph: LocalGraph) -> None:
    st.title("Data")
    st.write(
        "The whole graph as downloadable files. Statements are LaTeX between `$...$`. "
        "`layer` says where a link came from: `stated` (one sentence), `lexical` (from the wording of a term) "
        "or `inferred` (derived by reasoning, see the Graph page)."
    )
    payload = {"entities": graph.entities, "relationships": graph.relationships}
    ent_rows = [
        {**e, "tags": "; ".join(e["tags"]), "id": slugify(e["name"])} for e in graph.entities
    ]
    ent_df = pd.DataFrame(ent_rows)[["id", "name", "category", "status", "tags", "description", "credit", "lean", "lean_note", "authors", "date", "url", "review", "data_source", "source_title"]]
    rel_df = pd.DataFrame(graph.relationships)[["source", "relationship", "target", "layer", "evidence", "data_source"]]
    jsonl = "\n".join(
        json.dumps(
            {"id": slugify(e["name"]), "name": e["name"], "statement_latex": e["description"],
             "status": e["status"], "tags": e["tags"]},
            ensure_ascii=False,
        )
        for e in graph.entities if e["status"]
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("graph.json", json.dumps(payload, ensure_ascii=False, indent=2), "graph.json", "application/json")
    c2.download_button("entities.csv", ent_df.to_csv(index=False), "entities.csv", "text/csv")
    c3.download_button("relationships.csv", rel_df.to_csv(index=False), "relationships.csv", "text/csv")
    c4.download_button("problems.jsonl", jsonl, "problems.jsonl", "application/jsonl")

    st.subheader("Fields")
    st.dataframe(
        pd.DataFrame(
            [
                ("name, id", "Entity name and its URL slug"),
                ("category", "Concept, Property, Theorem or Conjecture"),
                ("status", "open, progress (open with partial results), reported (claimed in a preprint), verified (machine-checked, human review pending), solved, disproved. Empty for concepts and papers"),
                ("description", "Statement (LaTeX) for problems, definition sentence for concepts"),
                ("tags, credit", "Subject tags; who proved or conjectured it, and progress notes"),
                ("lean, lean_note", "Lean formalization status if known, else empty. Not exhaustive; verify before citing"),
                ("authors, date, url, review", "For papers only: who wrote it, when, a link to the source, and its review status"),
                ("relationships.layer", "stated, lexical or inferred"),
            ],
            columns=["Field", "Meaning"],
        ),
        hide_index=True, width="stretch",
    )
    st.subheader("Load it")
    st.code(
        "import pandas as pd\n"
        "entities = pd.read_csv('entities.csv')\n"
        "links = pd.read_csv('relationships.csv')\n"
        "derived = links[links.layer == 'inferred']",
        language="python",
    )
    st.caption(
        "Licences: the curated problem statements are written for this demo. Concepts and definition sentences "
        "come from MIT OpenCourseWare 6.042J (Lehman, Leighton, Meyer), CC BY-NC-SA 3.0. Check terms before reuse."
    )


# ----------------------------------------------------------- interactive graph

_HTML = """
<div style="display:flex;gap:10px;font-family:Helvetica,Arial,sans-serif">
  <div id="net" style="flex:1;height:__H__px;border:1px solid #e5e7eb;border-radius:8px;background:#fff"></div>
  <div id="panel" style="width:250px;font-size:13px;color:#111827;overflow:auto;max-height:__H__px">
    <b>Click a node</b> to see its details. Double-click opens its page. Drag to rearrange, scroll to zoom.
  </div>
</div>
<script>
var DATA = __DATA__;
function appUrl(slug){
  try { var l = window.parent.location; return l.origin + l.pathname + "?p=" + slug; } catch(e) { return null; }
}
function boot(){
  var nodes = new vis.DataSet(DATA.nodes), edges = new vis.DataSet(DATA.edges);
  var net = new vis.Network(document.getElementById("net"), {nodes: nodes, edges: edges}, {
    physics: {solver: "forceAtlas2Based", forceAtlas2Based: {gravitationalConstant: -40, springLength: 100, centralGravity: 0.02},
              stabilization: {iterations: 300}},
    nodes: {font: {size: 15}, borderWidth: 1, margin: 8},
    edges: {arrows: "to", font: {size: 11, align: "middle", strokeWidth: 3, strokeColor: "#ffffff"}, smooth: {type: "dynamic"}},
    interaction: {hover: true}
  });
  window.net = net;
  net.once("stabilizationIterationsDone", function(){ net.fit({animation: false}); });
  function esc(t){ return String(t).replace(/[&<>]/g, function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;"}[c];}); }
  net.on("click", function(p){
    if(!p.nodes.length) return;
    var n = nodes.get(p.nodes[0]), u = appUrl(n.slug);
    var h = "<h3 style='margin:0 0 4px'>" + esc(n.label) + "</h3><div style='color:#6b7280'>" + esc(n.meta) + "</div>";
    if(n.text) h += "<p>" + esc(n.text) + "</p>";
    if(n.tags) h += "<div style='color:#6b7280'>" + esc(n.tags) + "</div>";
    if(u) h += "<p><a href='" + u + "' target='_blank'>Open page &#8599;</a></p>";
    document.getElementById("panel").innerHTML = h;
  });
  net.on("doubleClick", function(p){
    if(!p.nodes.length) return;
    var u = appUrl(nodes.get(p.nodes[0]).slug); if(u) window.open(u, "_blank");
  });
}
function fail(){ document.getElementById("net").innerHTML = "<p style='padding:12px'>The interactive graph could not load. Tick “Static image” above.</p>"; }
function load(src, ok, bad){ var s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = bad; document.head.appendChild(s); }
var base = ""; try { base = window.parent.location.origin; } catch(e) {}
load(base + "/app/static/vis-network.min.js", boot, function(){
  load("https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js", boot, fail);
});
</script>
"""


def _plain_latex(text: str) -> str:
    return (text.replace("$", "").replace("\\tfrac", "").replace("\\dfrac", "").replace("\\varepsilon", "ε")
            .replace("\\to", "→").replace("\\infty", "∞").replace("\\le", "≤").replace("\\ge", "≥")
            .replace("\\mathbb", "").replace("\\mathrm", "").replace("\\operatorname", "").replace("\\", ""))


def _wrap(name: str, width: int = 20, lines: int = 3) -> str:
    """Wrap a long title over a few lines; the full name stays in the side panel."""
    parts = textwrap.wrap(name, width)
    if len(parts) > lines:
        parts = parts[:lines]
        parts[-1] = parts[-1].rstrip(" ,;:") + "…"
    return "\n".join(parts)


def interactive_graph(nodes: list[dict], edges: list[dict], height: int = 600) -> None:
    vis_nodes = []
    for n in nodes:
        is_prop = n["category"] == "Property"
        is_paper = n["category"] == "Paper"
        meta = n["category"] + (" · " + STATUS_LABELS.get(n["status"], n["status"]) if n["status"] else "")
        vis_nodes.append({
            "id": n["name"], "label": _wrap(n["name"]),
            "shape": "ellipse" if is_prop else "box",
            "widthConstraint": {"maximum": 170},
            "color": {"background": "#dbeafe" if is_prop else "#f5f3ff" if is_paper else VIS_COLOURS.get(n["status"], "#e5e7eb"), "border": "#6b7280"},
            "slug": slugify(n["name"]), "meta": meta,
            "text": _plain_latex(n["description"])[:260], "tags": ", ".join(n["tags"][:3]),
        })
    vis_edges = []
    for e in edges:
        inferred = e.get("layer") == "inferred"
        vis_edges.append({
            "from": e["source"], "to": e["target"],
            "label": ("NEW: " if inferred else "") + REL_LABEL.get(e["relationship"], e["relationship"].lower()),
            "dashes": inferred or e["relationship"] == "SPECIAL_CASE_OF",
            "width": 3 if inferred else 1.2,
            "color": {"color": "#dc2626" if inferred else "#9ca3af"},
            "font": {"color": "#dc2626" if inferred else "#6b7280"},
            "title": e.get("evidence", ""),
        })
    data = json.dumps({"nodes": vis_nodes, "edges": vis_edges}, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML.replace("__DATA__", data).replace("__H__", str(height))
    if hasattr(st, "iframe"):  # newer Streamlit; components.html is deprecated there
        st.iframe(html, height=height + 10)
    else:
        components.html(html, height=height + 10)


# -------------------------------------------------------------------- frontier

def _chain_md(chain: list[str]) -> str:
    return " ⇒ ".join(f"**{c}**" if i in (0, len(chain) - 1) else c for i, c in enumerate(chain))


def render_frontier(graph: LocalGraph) -> None:
    papers = [e for e in graph.entities if e["category"] == "Paper"]
    st.title("Research frontier")
    st.write(
        f"{len(papers)} recent results and papers (2024–2026) were added to the graph by hand, each from its public "
        "abstract or announcement with a link. The software then asks one question: **what does the graph show "
        "that no single paper says?**"
    )
    st.warning(
        "Status matters here. A result is labelled *peer reviewed*, *machine-verified*, or *preprint*. "
        "Everything on this page that depends on a preprint or an unrefereed claim is conditional on that claim. "
        "Nothing here is a verdict."
    )

    tab_status, tab_links, tab_bridges, tab_ladders, tab_papers, tab_graph = st.tabs(
        ["Status changes", "New implications", "New connections", "Progress", "Papers", "Graph"]
    )

    # ---- 1. conditional statuses
    with tab_status:
        rows = conditional_statuses(graph)
        st.write(
            "If a recent claim stands, other problems change status through implications that were already "
            "known. The graph follows those chains automatically."
        )
        if not rows:
            st.info("No status changes follow from the current data.")
        for i, row in enumerate(rows):
            with st.container(border=True):
                verb = "follows if" if row["effect"] == "holds" else "fails because"
                st.markdown(
                    f"**{row['target']}** {verb} **{row['because']}** holds "
                    f"({row['tier_text']})."
                )
                st.markdown(f"Chain: {_chain_md(row['chain'])}")
                own = STATUS_LABELS.get(row["own_status"], row["own_status"])
                st.caption(
                    f"Recorded status of {row['target']}: {own}. "
                    + ("The premise comes from a recent result added here." if row["uses_recent"] else "")
                )
                st.button("Open " + row["target"] + " →", key=f"fs_{i}", on_click=go, args=("Browse", row["target"]))
        with st.expander("How this works"):
            st.markdown(
                "- Take every problem whose status is *solved*, *machine-verified* or *reported*.\n"
                "- Follow the stated implications forward: if A holds and A ⇒ B, then B holds.\n"
                "- If a problem is *disproved*, follow implications backward: whatever implied it fails.\n"
                "- Problems that are already settled are skipped.\n\n"
                "The result is only as strong as the weakest claim in the chain. "
                "A *machine-verified* premise has not been through human refereeing."
            )

    # ---- 2. derived implications
    with tab_links:
        derived = derive_implications(graph)
        new = [d for d in derived if d["uses_recent"]]
        old = [d for d in derived if not d["uses_recent"]]
        st.write(
            "Chains of stated implications give links that nobody wrote down. "
            f"**{len(new)}** of the {len(derived)} derived below need a link from the recent papers."
        )
        st.subheader("Needs the recent papers")
        for d in new:
            with st.container(border=True):
                st.markdown(f"★ {_chain_md(d['chain'])}")
                with st.expander("Evidence for each step"):
                    st.caption(d["evidence"])
        st.subheader("Already derivable from the older entries")
        st.caption("Shown for comparison: the same reasoning applied to the original curated set.")
        for d in old:
            with st.container(border=True):
                st.markdown(_chain_md(d["chain"]))

    # ---- 3. bridges
    with tab_bridges:
        found = bridges(graph)
        st.write(
            "Before the papers were added these problems were in separate groups with no path between them. "
            "A recent paper now joins them."
        )
        if not found:
            st.info("No groups are newly connected.")
        for i, b in enumerate(found):
            with st.container(border=True):
                a = ", ".join(b["group_a"][:4]) + ("…" if len(b["group_a"]) > 4 else "")
                c = ", ".join(b["group_b"][:4]) + ("…" if len(b["group_b"]) > 4 else "")
                st.markdown(f"**{a}**  ↔  **{c}**")
                kind = ("joined by implications (a shared consequence)" if b["logical"]
                        else "joined by shared methods or subject matter, which is weaker than implication")
                st.caption(f"{b['hops']} steps · {kind}")
                names = {b["start"], b["end"]}
                edges = []
                for step in b["steps"]:
                    names |= {step["from"], step["to"]}
                    edges.append({"source": step["from"], "target": step["to"], "relationship": step["relationship"], "layer": "stated"})
                nodes = [e for e in graph.entities if e["name"] in names]
                dot = to_dot(nodes, edges)
                if b["hops"] > 3:
                    dot = dot.replace("rankdir=LR", "rankdir=TB")  # a long path reads better top to bottom
                st.graphviz_chart(dot, width="content" if b["hops"] > 3 else "stretch")
                with st.expander("Evidence for each step"):
                    for step in b["steps"]:
                        st.markdown(f"**{step['from']}** {REL_LABEL.get(step['relationship'], step['relationship'])} **{step['to']}**")
                        st.caption(step["evidence"])
        st.caption(
            "Example reading: a zero-density method for the zeta function was reused for Dirichlet L-functions, "
            "and that reuse gave a bound for the least Goldbach number in a residue class. That is a real "
            "chain of papers, but the Goldbach result concerns a variant, so it is a thematic bridge, not a step toward the conjecture."
        )

    # ---- 4. ladders
    with tab_ladders:
        ladders = ladder_progress(graph)
        st.write(
            "Where each recent result sits on a numeric scale between the old record and the conjecture. "
            "This measures the distance in one exponent only. It does not measure how hard the remaining gap is."
        )
        status_rows: dict[str, dict] = {}
        for r in conditional_statuses(graph):  # rows are sorted strongest premise first
            if r["effect"] == "holds":
                status_rows.setdefault(r["target"], r)
        for ladder in ladders:
            with st.container(border=True):
                st.markdown(f"**{ladder['name']}**")
                st.caption(ladder["meaning"])
                for step in ladder["steps"]:
                    st.markdown(f"{step['year']} · {step['entity']} · **{step['label']}**")
                    st.progress(step["fraction"], text=f"{step['fraction']:.0%} of the way from the first record to the target")
                st.markdown(f"Target: **{ladder['target']}** (value {ladder['target_value']:g})")
                cond = status_rows.get(ladder["target"])
                if cond:
                    st.info(
                        f"Separately, the graph shows this target would follow from **{cond['because']}** "
                        f"({cond['tier_text']}). If that claim stands, the scale is moot for this problem."
                    )

    # ---- 5. papers
    with tab_papers:
        st.caption("Summaries are written in our own words from public abstracts or announcements. Open the link for the real text.")
        for i, paper in enumerate(sorted(papers, key=lambda e: e["date"], reverse=True)):
            with st.container(border=True):
                st.markdown(f"**{paper['name']}**")
                st.caption(f"{paper['authors']} · {paper['date']} · review status: **{paper['review']}**")
                st.write(paper["description"])
                links = graph.connections(paper["name"])
                if links:
                    st.caption("Connected to: " + "; ".join(
                        f"{REL_LABEL.get(c['relationship'], c['relationship'])} {c['other_name']}" for c in links if c["direction"] == "outgoing"
                    ))
                c1, c2 = st.columns([1, 5])
                c1.button("Open →", key=f"pp_{i}", on_click=go, args=("Browse", paper["name"]))
                if paper["url"]:
                    c2.markdown(f"[Source]({paper['url']})")

    # ---- 6. graph
    with tab_graph:
        keep = {e["name"] for e in graph.entities if e.get("origin") == "recent"}
        for r in graph.relationships:
            if r["source"] in keep or r["target"] in keep:
                keep |= {r["source"], r["target"]}
        edges = [r for r in graph.relationships if r["source"] in keep and r["target"] in keep
                 and (r["relationship"] != "IMPLIES" or r.get("layer") != "inferred" or r.get("origin") == "recent")]
        nodes = [e for e in graph.entities if e["name"] in keep]
        st.caption("Violet notes are papers. Red dashed edges are implications the software derived.")
        interactive_graph(nodes, edges)
