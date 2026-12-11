from src.definitions import HAS_PROP, SHARES, SPECIAL, build_graph, extract_definitions, parse_definition

TEXT = [
    "A relation that is transitive and irreflexive is called a strict partial order.",
    "A binary relation on a set is a weak partial order iff it is transitive, reflexive, and antisymmetric.",
    "A partial order for which every two different elements are comparable is called a linear order.",
    "A relation is an equivalence relation if it is reflexive, symmetric, and transitive.",
    "An acyclic graph is called a forest. A connected acyclic graph is called a tree.",
    "A directed acyclic graph (DAG) is a directed graph with no cycles.",
    "A digraph D is a DAG iff D^+ is asymmetric.",
]


def edges(graph, layer=None):
    return {(e.source, e.relationship, e.target) for e in graph.edges if layer is None or e.layer == layer}


def test_parse_shapes():
    d = parse_definition(TEXT[0])
    assert (d.term, d.genus, d.properties) == ("strict partial order", "relation", ["transitive", "irreflexive"])
    d = parse_definition(TEXT[1])
    assert d.term == "weak partial order" and d.properties == ["transitive", "reflexive", "antisymmetric"]
    d = parse_definition("A connected acyclic graph is called a tree.")
    assert (d.term, d.genus, d.properties) == ("tree", "graph", ["connected", "acyclic"])
    assert parse_definition(TEXT[2]).genus == "partial order"


def test_ordinary_sentences_are_ignored():
    for sentence in [
        "The set of all subsets is a large collection of objects with interesting structure.",
        "Each of the three students said that the proof was called off.",
        "A number of the form sb + tc is called an integer linear combination of b and c.",
    ]:
        assert parse_definition(sentence) is None


def test_alias_merges_dag_with_full_name():
    defs = {d.term: d for d in extract_definitions(TEXT)}
    assert "directed acyclic graph" in defs and "dag" not in defs


def test_stated_and_lexical_edges():
    g = build_graph(extract_definitions(TEXT))
    assert ("tree", HAS_PROP, "connected") in edges(g, "stated")
    assert ("strict partial order", SPECIAL, "partial order") in edges(g, "lexical")


def test_inferred_edges_are_not_stated_in_the_text():
    g = build_graph(extract_definitions(TEXT))
    inferred = edges(g, "inferred")
    assert ("tree", SPECIAL, "forest") in inferred                       # property comparison
    assert ("equivalence relation", SHARES, "weak partial order") in inferred  # hidden shared concept
    assert ("partial order", HAS_PROP, "transitive") in inferred         # common to all kinds
    assert ("linear order", HAS_PROP, "transitive") in inferred          # passed down
    assert ("weak partial order", SPECIAL, "relation") in inferred       # chain through binary relation
    # nothing inferred duplicates a stated or lexical edge
    assert not inferred & edges(g, "stated") and not inferred & edges(g, "lexical")


def test_every_inference_carries_its_reasoning():
    g = build_graph(extract_definitions(TEXT))
    assert g.inferred() and all(len(e.evidence) > 20 for e in g.inferred())


def test_no_inference_without_a_common_ancestor():
    # two unrelated concepts with nested properties must not be linked
    g = build_graph(extract_definitions([
        "A connected acyclic graph is called a tree.",
        "A relation that is connected is called a chain.",
    ]))
    assert ("tree", SPECIAL, "chain") not in edges(g)
