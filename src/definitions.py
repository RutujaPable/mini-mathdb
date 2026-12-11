"""Extract formal definitions from text, build a small concept graph, and infer new links.

Three layers, each kept separate so a reader can see why an edge exists:

  stated    - read directly from one definition sentence (with the sentence as evidence)
  lexical   - a multi-word term ends with another term ("strict partial order" -> "partial order")
  inferred  - derived by reasoning over the other edges, with the chain of reasons attached

Only a few sentence shapes are recognised. Anything else is ignored, so the output has
low recall but each edge can be checked against its evidence. Inference is only as good
as the definitions it starts from: a rule such as "A's properties include all of B's, so
A is a kind of B" is sound when the definitions are complete, and the text is not
guaranteed to give complete definitions. All inferred edges are suggestions for review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

SPECIAL = "SPECIAL_CASE_OF"
HAS_PROP = "HAS_PROPERTY"
SHARES = "SHARES_PROPERTIES_WITH"

_WORD = r"[A-Za-z][A-Za-z\-]*"
_PHRASE = rf"{_WORD}(?:\s+{_WORD}){{0,3}}"
_ART = r"(?:an?|the)"
_ADJ = re.compile(r"(ed|ic|al|ive|ous|ble|ant|ent|ar|ary|ite|ing|ful|less|free)$")
_STOP = {"a", "an", "the", "of", "in", "on", "is", "are", "that", "which", "if", "iff", "it", "with", "for", "to", "and", "or", "not"}


@dataclass
class Definition:
    term: str
    genus: str = ""                      # the broader class named in the sentence
    properties: list[str] = field(default_factory=list)  # single-word adjectives
    free_text: list[str] = field(default_factory=list)   # longer conditions, shown but not reasoned over
    kind: str = "class"                  # "class" or "property"
    evidence: str = ""
    page: int | None = None
    alias: str = ""                      # e.g. "dag" for "directed acyclic graph (DAG)"


@dataclass
class Edge:
    source: str
    relationship: str
    target: str
    layer: str                           # stated | lexical | inferred
    evidence: str = ""
    page: int | None = None


# --------------------------------------------------------------------- sentences

def split_sentences(paragraphs: list[str], pages: list[int | None] | None = None) -> list[tuple[str, int | None]]:
    out: list[tuple[str, int | None]] = []
    for index, paragraph in enumerate(paragraphs):
        text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", paragraph)
        text = re.sub(r"\s*\n\s*", " ", text).strip()
        page = pages[index] if pages and index < len(pages) else None
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z“\"(\[])", text):
            sentence = sentence.strip()
            if 20 <= len(sentence) <= 260:
                out.append((sentence, page))
    return out


def _clean(sentence: str) -> str:
    s = re.sub(r"^(?:Definition|Theorem|Lemma|Corollary)\s+[\d.]+\s*", "", sentence).strip()
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r",\s*[A-Za-z]\d*\s*,", "", s)        # ", R," variable names
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".").strip()


def _term(text: str) -> str | None:
    text = re.sub(r"\s+", " ", text.strip().strip(",;:").strip()).lower()
    text = re.sub(r"\s+[a-z]\d?$", "", text)  # "digraph d" -> "digraph"
    words = text.split()
    if not 1 <= len(words) <= 4 or not re.fullmatch(rf"{_WORD}(?:\s+{_WORD})*", text):
        return None
    if any(w in _STOP for w in words):
        return None
    return text


def _split_list(text: str) -> list[str]:
    parts = re.split(r",\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _props(text: str) -> tuple[list[str], list[str]]:
    """Split 'reflexive, symmetric, and transitive' into adjectives; otherwise free text."""
    items = _split_list(text)
    if items and all(re.fullmatch(r"[a-z][a-z\-]+", i.lower()) and i.lower() not in _STOP for i in items):
        return [i.lower() for i in items], []
    clause = text.strip()
    return [], ([clause] if 0 < len(clause.split()) <= 14 else [])


# ---------------------------------------------------------------------- patterns

def parse_definition(sentence: str, page: int | None = None) -> Definition | None:
    s = _clean(sentence)

    # T1: "A relation that is transitive and irreflexive is called a strict partial order"
    #     "A partial order for which every two different elements are comparable is called a linear order"
    #     "A connected acyclic graph is called a tree"
    m = re.match(rf"^{_ART}\s+(?P<subj>.+?)\s+(?:is|are)\s+(?:called|said to be|known as)\s+{_ART}\s+(?P<term>{_PHRASE})$", s, re.I)
    if m:
        term = _term(m["term"])
        subj = m["subj"]
        if term:
            m2 = re.match(rf"^(?P<genus>{_PHRASE})\s+(?:that|which)\s+(?:is|are)\s+(?P<props>.+)$", subj, re.I)
            m3 = re.match(rf"^(?P<genus>{_PHRASE})\s+for which\s+(?P<props>.+)$", subj, re.I)
            if m2 or m3:
                mm = m2 or m3
                genus = _term(mm["genus"])
                props, free = _props(mm["props"])
                if genus and (props or free):
                    return Definition(term, genus, props, free, "class", sentence, page)
            elif re.fullmatch(rf"{_WORD}(?:\s+{_WORD}){{0,3}}", subj) and len(subj.split()) >= 2:
                words = subj.lower().split()
                genus, mods = words[-1], words[:-1]
                if len(mods) <= 3 and all(w not in _STOP and _ADJ.search(w) for w in mods):
                    return Definition(term, genus, mods, [], "class", sentence, page)

    # T2: "A relation is an equivalence relation if it is reflexive, symmetric, and transitive"
    #     "A binary relation on a set is a weak partial order iff it is transitive, reflexive, and antisymmetric"
    m = re.match(
        rf"^{_ART}\s+(?P<genus>{_PHRASE}?)(?:\s+on\s+{_ART}\s+{_WORD})?\s+is\s+(?:said to be\s+)?{_ART}\s+(?P<term>{_PHRASE})\s+(?:iff|if and only if|if)\s+(?:it\s+(?:is|has)\s+)?(?P<props>.+)$",
        s, re.I)
    if m:
        term, genus = _term(m["term"]), _term(m["genus"])
        props, free = _props(m["props"])
        if term and genus and term != genus and (props or free):
            return Definition(term, genus, props, free, "class", sentence, page)

    # T3: "A binary relation on a set is irreflexive iff NOT(a R a) for all a"  (a property definition)
    m = re.match(
        rf"^{_ART}\s+(?P<genus>{_PHRASE}?)(?:\s+on\s+{_ART}\s+{_WORD})?\s+is\s+(?P<prop>[a-z][a-z\-]{{3,}})\s+(?:iff|if and only if|when),?(?:\s+(?P<rest>.+))?$",
        s, re.I)
    if m and m["prop"].lower() not in _STOP:
        genus, prop = _term(m["genus"]), m["prop"].lower()
        if genus:
            rest = (m["rest"] or "").strip()
            return Definition(prop, genus, [], [rest[:120]] if rest else [], "property", sentence, page)

    # T4: "A directed acyclic graph is a directed graph with no cycles"
    m = re.match(rf"^{_ART}\s+(?P<term>{_PHRASE})(?:\s*\((?P<alias>[A-Za-z]+)\))?\s+is\s+{_ART}\s+(?P<genus>{_PHRASE})\s+(?:with|in which|having)\s+(?P<rest>.+)$", s, re.I)
    if m:
        term, genus = _term(m["term"]), _term(m["genus"])
        if term and genus and term != genus and set(genus.split()[:-1]) <= set(term.split()):
            return Definition(term, genus, [], [m["rest"][:120]], "class", sentence, page,
                              alias=(m["alias"] or "").lower())
    return None


def extract_definitions(paragraphs: list[str], pages: list[int | None] | None = None) -> list[Definition]:
    parsed = [d for sentence, page in split_sentences(paragraphs, pages) if (d := parse_definition(sentence, page))]
    aliases = {d.alias: d.term for d in parsed if d.alias}
    found: dict[str, Definition] = {}
    for d in parsed:
        d.term = aliases.get(d.term, d.term)   # "dag" is the same concept as "directed acyclic graph"
        d.genus = aliases.get(d.genus, d.genus)
        if d.term != d.genus and d.term not in found:
            found[d.term] = d
    return list(found.values())


# ------------------------------------------------------------------------- graph

@dataclass
class DefinitionGraph:
    definitions: dict[str, Definition]
    nodes: dict[str, str]                 # name -> "Concept" | "Property"
    edges: list[Edge]

    def inferred(self) -> list[Edge]:
        return [e for e in self.edges if e.layer == "inferred"]


def build_graph(definitions: list[Definition], infer: bool = True) -> DefinitionGraph:
    defs = {d.term: d for d in definitions}
    nodes: dict[str, str] = {}
    edges: list[Edge] = []
    seen: set[tuple[str, str, str]] = set()

    def add(src: str, rel: str, tgt: str, layer: str, evidence: str = "", page: int | None = None) -> None:
        if src == tgt or (src, rel, tgt) in seen:
            return
        seen.add((src, rel, tgt))
        edges.append(Edge(src, rel, tgt, layer, evidence, page))

    for d in definitions:
        nodes[d.term] = "Property" if d.kind == "property" else "Concept"
    for d in definitions:
        if d.kind == "property":
            continue
        if d.genus:
            nodes.setdefault(d.genus, "Concept")
            add(d.term, SPECIAL, d.genus, "stated", d.evidence, d.page)
        for p in d.properties:
            nodes.setdefault(p, "Property")
            add(d.term, HAS_PROP, p, "stated", d.evidence, d.page)

    # lexical: a term that ends with another term is a kind of it
    names = [n for n, k in nodes.items() if k == "Concept"]
    for name in names:
        words = name.split()
        for i in range(1, len(words)):
            tail = " ".join(words[i:])
            if tail in nodes and nodes[tail] == "Concept":
                add(name, SPECIAL, tail, "lexical", f"“{name}” ends with “{tail}”")
                break

    if infer:
        _infer(nodes, edges, add, defs)
    used = {e.source for e in edges} | {e.target for e in edges}
    nodes = {n: k for n, k in nodes.items() if n in used}
    return DefinitionGraph(defs, nodes, edges)


def _parents(edges: list[Edge]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for e in edges:
        if e.relationship == SPECIAL:
            out.setdefault(e.source, set()).add(e.target)
    return out


def _ancestors(name: str, parents: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = [name]
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def _path(src: str, tgt: str, parents: dict[str, set[str]]) -> list[str] | None:
    queue = [[src]]
    seen = {src}
    while queue:
        path = queue.pop(0)
        for p in sorted(parents.get(path[-1], ())):
            if p == tgt:
                return path + [p]
            if p not in seen:
                seen.add(p)
                queue.append(path + [p])
    return None


def _infer(nodes: dict[str, str], edges: list[Edge], add, defs: dict[str, Definition]) -> None:
    # 1. transitivity of "is a kind of"
    parents = _parents(edges)
    direct = {(e.source, e.target) for e in edges if e.relationship == SPECIAL}
    for name in [n for n, k in nodes.items() if k == "Concept"]:
        for anc in sorted(_ancestors(name, parents)):
            if (name, anc) not in direct:
                path = _path(name, anc, parents)
                if path:
                    add(name, SPECIAL, anc, "inferred", "Chain: " + " → ".join(path) + " (each step is a kind of the next)")

    # 2. property subsumption: if A has every property of B (and more), A is a kind of B
    parents = _parents(edges)
    own: dict[str, set[str]] = {}
    for e in edges:
        if e.relationship == HAS_PROP and e.layer == "stated":
            own.setdefault(e.source, set()).add(e.target)

    def effective(name: str) -> set[str]:
        props = set(own.get(name, ()))
        for a in _ancestors(name, parents):
            props |= own.get(a, set())
        return props

    eff = {n: effective(n) for n in nodes if nodes[n] == "Concept" and effective(n)}
    for a, b in combinations(sorted(eff), 2):
        for x, y in ((a, b), (b, a)):
            if eff[x] > eff[y] and y not in _ancestors(x, parents) and x not in _ancestors(y, parents):
                shared_root = (_ancestors(x, parents) | {x}) & (_ancestors(y, parents) | {y})
                if not shared_root:
                    continue  # no common ancestor: properties alone are not enough
                extra = ", ".join(sorted(eff[x] - eff[y]))
                add(x, SPECIAL, y, "inferred",
                    f"“{x}” has every property of “{y}” ({', '.join(sorted(eff[y]))}) plus {extra}, "
                    f"and both are kinds of {sorted(shared_root)[0]}.")

    # 3. shared properties without either containing the other: a concept the text never names
    parents = _parents(edges)
    for a, b in combinations(sorted(eff), 2):
        common = eff[a] & eff[b]
        if len(common) < 2 or eff[a] <= eff[b] or eff[b] <= eff[a]:
            continue
        if a in _ancestors(b, parents) or b in _ancestors(a, parents):
            continue
        add(a, SHARES, b, "inferred",
            f"Both are defined as having {', '.join(sorted(common))}. A concept with exactly these "
            f"properties is not named in the text; each of “{a}” and “{b}” is a special case of it.")

    # 4. what all known kinds of a concept have in common, the concept itself needs: pass it
    #    up to the parent, then down to the parent's other descendants
    parents = _parents(edges)
    children: dict[str, set[str]] = {}
    for child, ps in parents.items():
        for parent in ps:
            children.setdefault(parent, set()).add(child)
    for parent, kids in sorted(children.items()):
        if nodes.get(parent) != "Concept" or own.get(parent):
            continue

        def refines(k: str) -> bool:
            # "A partial order for which ... is a linear order": adds a condition to the parent,
            # so it says nothing about what the parent itself must satisfy.
            d = defs.get(k)
            return bool(d and d.genus == parent and d.free_text and not d.properties)

        kids = {k for k in kids if not refines(k)}
        if len(kids) < 2 or any(not eff.get(k) for k in kids):
            continue  # a kind with no recorded properties: nothing is common to all kinds
        common = set.intersection(*(eff[k] for k in kids))
        for prop in sorted(common):
            nodes.setdefault(prop, "Property")
            add(parent, HAS_PROP, prop, "inferred",
                f"Every known kind of “{parent}” ({', '.join(sorted(kids))}) is defined as {prop}, "
                f"so “{parent}” is {prop}.")
            for other in sorted(n for n in nodes if nodes[n] == "Concept" and parent in _ancestors(n, parents)):
                if prop not in eff.get(other, set()) and not any(
                    e.source == other and e.target == prop for e in edges
                ):
                    add(other, HAS_PROP, prop, "inferred",
                        f"“{other}” is a kind of “{parent}”, and “{parent}” is {prop} (see above).")
