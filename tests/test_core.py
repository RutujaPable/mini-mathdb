import json

import pymupdf

from src.document_parser import extract_document
from src.exporter import build_export
from src.relationships import combine_entity_names, extract_relationship_candidates
from src.text_utils import normalize_name
from src.textrank_extractor import (
    extract_textrank_phrases,
    find_context_evidence,
    find_context_sentence,
    find_mention_evidence,
    find_related_context_evidence,
)


def test_normalize_name_collapses_case_and_spaces():
    assert normalize_name("  Equivalence   Relation ") == "equivalence relation"


def test_html_extraction_removes_non_content_and_uses_page_title():
    html = b"""
    <html><head><title>Relations and Functions</title><style>.x { color:red; }</style></head>
    <body>
      <nav>Home Menu</nav>
      <main><h1>Relations</h1><p>A relation is a subset of a Cartesian product.</p>
      <script>secret_function()</script></main>
      <footer>Copyright 2026</footer>
    </body></html>
    """
    result = extract_document("demo.html", html)
    assert "Relations" in result.text
    assert "Cartesian product" in result.text
    assert "secret_function" not in result.text
    assert "Home Menu" not in result.text
    assert "Copyright 2026" not in result.text
    assert result.source_title == "Relations and Functions"


def test_pdf_extraction_removes_repeated_headers_and_page_numbers():
    pdf = pymupdf.open()
    for number in (1, 2):
        page = pdf.new_page(width=595, height=842)
        page.insert_text((50, 30), "MATH 101 NOTES")
        page.insert_text((50, 250), f"A binary relation appears in section {number}.")
        page.insert_text((50, 820), str(number))
    pdf.set_metadata({"title": "Introduction to Relations", "author": "A. Author"})
    data = pdf.tobytes()
    pdf.close()

    result = extract_document("notes.pdf", data)
    assert result.source_title == "Introduction to Relations"
    assert result.source_author == "A. Author"
    assert "binary relation" in result.text
    assert "MATH 101 NOTES" not in result.text
    assert "Page 1" not in result.text
    assert "Page 2" not in result.text
    assert any("headers/footers" in warning for warning in result.warnings)


def test_textrank_returns_ranked_phrases_from_the_text():
    text = (
        "A relation is a subset of a Cartesian product. "
        "A function is a special kind of relation. "
        "An equivalence relation is reflexive, symmetric, and transitive. "
    ) * 4
    results = extract_textrank_phrases(text, limit=10)
    assert results
    assert all("phrase" in item and "score" in item for item in results)
    assert len(results) <= 10


def test_textrank_excludes_noise_and_generic_one_word_terms():
    text = (
        "A function is a mathematical object. A binary relation relates elements. "
        "An equivalence relation is reflexive, symmetric, and transitive. "
        "A partial order is another relation. "
        "A function probability function is not a target term. "
        "The function problem give phrase should not be generated. "
    ) * 4
    phrases = {item["phrase"] for item in extract_textrank_phrases(text, limit=20)}
    assert "binary relation" in phrases
    assert "equivalence relation" in phrases
    assert "partial order" in phrases
    assert "function probability function" not in phrases
    assert "function problem give" not in phrases
    assert "function" not in phrases


def test_textrank_canonicalizes_function_composition_aliases():
    text = (
        "Function composition applies one function and then another. "
        "The composition of functions is defined by applying the first mapping. "
    ) * 3
    phrases = {item["phrase"] for item in extract_textrank_phrases(text, limit=20)}
    assert "function composition" in phrases
    assert "composition of functions" not in phrases


def test_textrank_does_not_force_topic_balance():
    text = (
        "A binary relation is defined on a set. An equivalence relation is reflexive. "
        "A strict partial order is irreflexive and transitive. "
    ) * 3
    phrases = [item["phrase"] for item in extract_textrank_phrases(text, limit=10)]
    assert phrases
    assert all(item in {
        "binary relation", "equivalence relation", "strict partial order",
        "reflexive", "transitive",
    } for item in phrases)


def test_context_sentence_drops_a_preceding_heading():
    text = (
        "Terminology extraction\n"
        "The cartesian product of two sets is the set of all ordered pairs.\n\n"
        "Further discussion follows."
    )
    sentence = find_context_sentence(text, "cartesian product")
    assert sentence.startswith("The cartesian product")
    assert "Terminology extraction" not in sentence


def test_context_sentence_prefers_a_complete_equivalence_definition():
    text = (
        "That is, E is an equivalence relation.\n"
        "A relation is an equivalence relation if it is reflexive, symmetric, and transitive."
    )
    sentence = find_context_sentence(text, "equivalence relation")
    assert "reflexive, symmetric, and transitive" in sentence


def test_textrank_does_not_extract_a_term_that_appears_only_in_a_heading():
    text = (
        "Inverse Relations and Images\n"
        "We have assumed that you already know about sets, sequences, and functions.\n"
        "The image of a set under a relation is called its inverse image."
    )
    phrases = {item["phrase"] for item in extract_textrank_phrases(text, limit=20)}
    assert "inverse relation" not in phrases


def test_relationship_extraction_accepts_one_explicit_unambiguous_assertion():
    paragraphs = ["Equivalence Relation implies Partial Order."]
    results = extract_relationship_candidates(
        paragraphs,
        ["Equivalence Relation", "Partial Order", "Function"],
    )
    assert len(results) == 1
    assert results[0]["relationship"] == "IMPLIES"
    assert results[0]["source"] == "Equivalence Relation"
    assert results[0]["target"] == "Partial Order"
    assert results[0]["status"] == "pending"
    assert results[0]["evidence"] == "Equivalence Relation implies Partial Order."


def test_relationship_extraction_rejects_sentences_with_more_than_two_entities():
    paragraphs = ["Equivalence Relation implies Partial Order and Partial Order implies Function."]
    results = extract_relationship_candidates(
        paragraphs,
        ["Equivalence Relation", "Partial Order", "Function"],
    )
    assert results == []


def test_relationship_extraction_rejects_negated_or_uncertain_claims():
    paragraphs = [
        "Equivalence Relation does not imply Partial Order.",
        "Equivalence Relation may imply Partial Order.",
        "Equivalence Relation is not equivalent to Partial Order.",
    ]
    results = extract_relationship_candidates(
        paragraphs,
        ["Equivalence Relation", "Partial Order"],
    )
    assert results == []


def test_relationship_extraction_reverses_is_an_example_of_direction():
    results = extract_relationship_candidates(
        ["Walk Relation is an example of Binary Relation."],
        ["Walk Relation", "Binary Relation"],
    )
    assert len(results) == 1
    assert results[0]["source"] == "Binary Relation"
    assert results[0]["relationship"] == "HAS_EXAMPLE"
    assert results[0]["target"] == "Walk Relation"


def test_relationship_extraction_can_read_two_independent_sentences():
    results = extract_relationship_candidates(
        ["A implies B. C implies D."],
        ["A", "B", "C", "D"],
    )
    assert len(results) == 2
    assert {(item["source"], item["target"]) for item in results} == {("A", "B"), ("C", "D")}


def test_relationships_can_use_new_document_entities_from_the_document():
    # The application passes local concepts here even if Neo4j is unavailable.
    endpoint_names = combine_entity_names([], ["Binary Relation", "Walk Relation"])
    assert endpoint_names == ["Binary Relation", "Walk Relation"]

    results = extract_relationship_candidates(
        ["A walk relation is an example of a binary relation."],
        endpoint_names,
    )
    assert len(results) == 1
    assert results[0]["source"] == "Binary Relation"
    assert results[0]["relationship"] == "HAS_EXAMPLE"
    assert results[0]["target"] == "Walk Relation"
    assert results[0]["evidence"] == "A walk relation is an example of a binary relation."


def test_combine_entity_names_merges_existing_and_document_names():
    names = combine_entity_names(
        ["Binary Relation", "Partial Order"],
        ["binary   relation", "Walk Relation"],
    )
    assert names == ["Binary Relation", "Partial Order", "Walk Relation"]


def test_export_includes_relationship_evidence():
    payload = json.loads(build_export(
        [],
        [{
            "source": "A",
            "relationship": "IMPLIES",
            "target": "B",
            "evidence": "A implies B.",
            "status": "pending",
        }],
        {"source_title": "Test"},
    ).decode("utf-8"))
    assert payload["relationships"][0]["evidence"] == "A implies B."


def test_textrank_rejects_incidental_mentions_without_definition_context():
    text = (
        "N is a partial function that satisfies this same definition, then the argument continues. "
        "Just because there is a surjective function f from W to A, the claim does not follow. "
    ) * 4
    phrases = {item["phrase"] for item in extract_textrank_phrases(text, limit=20)}
    # A valid vocabulary term remains reviewable even if this document only
    # mentions it. Its description must remain empty without definition evidence.
    assert "partial function" in phrases
    assert "surjective function" in phrases
    assert find_context_sentence(text, "partial function") == ""
    assert find_context_sentence(text, "surjective function") == ""


def test_textrank_accepts_a_term_used_as_the_subject_of_an_explanation():
    text = (
        "A partial function maps each input to at most one output. "
        "A surjective function maps onto its codomain. "
    ) * 3
    phrases = {item["phrase"] for item in extract_textrank_phrases(text, limit=20)}
    assert "partial function" in phrases
    assert "surjective function" in phrases


def test_relationship_extraction_does_not_treat_iff_as_concept_equivalence():
    results = extract_relationship_candidates(
        ["Strict Partial Order iff Walk Relation."],
        ["Strict Partial Order", "Walk Relation"],
    )
    assert results == []


def test_relationship_extraction_requires_nearby_endpoints():
    results = extract_relationship_candidates(
        ["Strict Partial Order is a concept discussed in this chapter and is equivalent to Walk Relation."],
        ["Strict Partial Order", "Walk Relation"],
    )
    assert results == []


def test_relationship_extraction_keeps_explicit_equivalence_evidence():
    results = extract_relationship_candidates(
        ["Strict Partial Order is equivalent to Walk Relation."],
        ["Strict Partial Order", "Walk Relation"],
    )
    assert len(results) == 1
    assert results[0]["relationship"] == "EQUIVALENT_TO"
    assert results[0]["evidence"] == "Strict Partial Order is equivalent to Walk Relation."


def test_definition_finder_rejects_negated_and_question_sentences():
    negative = "On the other hand, the property of being a linear order is not preserved."
    exercise = "How many total injective functions are there from set A to set B?"
    assert find_context_sentence(negative, "linear order") == ""
    assert find_context_sentence(exercise, "injective function") == ""


def test_definition_finder_accepts_positive_subject_definition():
    sentence = "A linear order is a partial order in which every pair is comparable."
    assert find_context_sentence(sentence, "linear order") == sentence


def test_definition_evidence_includes_pdf_page_number():
    paragraphs = [
        "A short introductory paragraph about sets.",
        "A binary relation is a set of ordered pairs over a given domain.",
    ]
    evidence = find_context_evidence(paragraphs, "binary relation", [4, 9])
    assert evidence == {
        "sentence": "A binary relation is a set of ordered pairs over a given domain.",
        "page": 9,
    }


def test_mention_evidence_is_separate_from_definition_evidence():
    paragraph = "How many total injective functions are there from set A to set B?"
    mention = find_mention_evidence([paragraph], "injective function", [12])
    definition = find_context_evidence([paragraph], "injective function", [12])
    assert mention["sentence"] == paragraph
    assert mention["page"] == 12
    assert definition["sentence"] == ""
    assert definition["page"] is None


def test_pdf_parser_preserves_paragraph_to_pdf_page_mapping():
    pdf = pymupdf.open()
    first = pdf.new_page(width=595, height=842)
    first.insert_text((50, 250), "A binary relation is a set of ordered pairs.")
    second = pdf.new_page(width=595, height=842)
    second.insert_text((50, 250), "A partial order is reflexive, antisymmetric, and transitive.")
    data = pdf.tobytes()
    pdf.close()

    result = extract_document("page-mapping.pdf", data)
    assert len(result.paragraphs) == len(result.paragraph_pages)
    assert result.paragraph_pages == [1, 2]


def test_html_parser_has_no_pdf_page_numbers():
    html = b"<html><body><main><p>A binary relation is a set of ordered pairs.</p></main></body></html>"
    result = extract_document("page-mapping.html", html)
    assert len(result.paragraphs) == len(result.paragraph_pages)
    assert result.paragraph_pages == [None]


def test_binary_relation_classification_is_not_mistaken_for_its_definition():
    statement = (
        "A binary relation on a set is a weak partial order iff it is "
        "transitive, reflexive, and antisymmetric."
    )
    assert find_context_sentence(statement, "binary relation") == ""
    assert find_context_sentence(statement, "weak partial order") == statement


def test_appositive_concept_definitions_are_supported():
    binary_relation = (
        "A binary relation, R, consists of a set, A, called the domain of R, "
        "a set, B, called the codomain of R, and a subset of A times B called its graph."
    )
    identity_relation = "The identity relation, IdA, on a set, A, is the equality relation:"
    assert find_context_sentence(binary_relation, "binary relation") == binary_relation
    assert find_context_sentence(identity_relation, "identity relation") == identity_relation


def test_walk_relation_definition_can_continue_into_the_next_pdf_text_block():
    paragraphs = [
        "So for any digraph, G, we are interested in a binary relation, G*, "
        "called the walk relation on V(G) where",
        "u G* v means there is a walk in G from u to v: (9.6)",
    ]
    evidence = find_context_evidence(paragraphs, "walk relation", [335, 335])
    assert "where u G* v means there is a walk in G from u to v" in evidence["sentence"]
    assert evidence["page"] == 335


def test_entity_export_preserves_definition_status_and_source_context():
    payload = json.loads(build_export(
        [{
            "name": "injective function",
            "category": "Concept",
            "description": "",
            "source_page": 14,
            "mention_context": "How many injective functions are there?",
            "status": "pending",
        }],
        [],
        {"source_title": "Test"},
    ).decode("utf-8"))
    record = payload["entities"][0]
    assert record["description"] == ""
    assert record["source_page"] == 14
    assert record["mention_context"] == "How many injective functions are there?"


def test_codomain_same_set_comparison_is_not_a_definition():
    sentence = "When the domain and codomain are the same set, A, we simply say the relation is on A."
    assert find_context_sentence(sentence, "codomain") == ""


def test_mit_textbook_partial_function_definition_gloss_is_selected():
    # Mathematics for Computer Science, PDF page 97 / printed page 88.
    sentence = (
        "So in general, functions may be partial functions, meaning that there "
        "may be domain elements for which the function is not defined."
    )
    evidence = find_context_evidence([sentence], "partial function", [97])
    assert evidence == {"sentence": sentence, "page": 97}


def test_mit_textbook_total_function_naming_definition_is_selected():
    # Mathematics for Computer Science, PDF page 97 / printed page 88.
    sentence = (
        "If a function is defined on every element of its domain, "
        "it is called a total function."
    )
    evidence = find_context_evidence([sentence], "total function", [97])
    assert evidence == {"sentence": sentence, "page": 97}


def test_mit_textbook_linear_order_naming_definition_is_selected():
    # Mathematics for Computer Science, PDF page 349 / printed page 340.
    sentence = (
        "A partial order for which every two different elements are "
        "comparable is called a linear order."
    )
    evidence = find_context_evidence([sentence], "linear order", [349])
    assert evidence == {"sentence": sentence, "page": 349}


def test_mit_textbook_incidental_partial_function_mention_is_not_a_definition():
    sentence = (
        "This operational approach interprets the specification as defining "
        "a partial function, f2, that is undefined everywhere but 0."
    )
    assert find_context_sentence(sentence, "partial function") == ""


def test_definition_finder_prefers_definition_over_incidental_mention_across_document():
    incidental = (
        "This operational approach interprets the specification as defining "
        "a partial function, f2, that is undefined everywhere but 0."
    )
    definition = (
        "So in general, functions may be partial functions, meaning that there "
        "may be domain elements for which the function is not defined."
    )
    evidence = find_context_evidence(
        [incidental, definition],
        "partial function",
        [191, 97],
    )
    assert evidence == {"sentence": definition, "page": 97}


def test_mit_textbook_binary_relation_definition_is_selected():
    # Mathematics for Computer Science, PDF page 98 / printed page 89.
    sentence = (
        "A binary relation, R, consists of a set, A, called the domain of R, "
        "a set, B, called the codomain of R, and a subset of A times B "
        "called the graph of R."
    )
    evidence = find_context_evidence([sentence], "binary relation", [98])
    assert evidence == {"sentence": sentence, "page": 98}


def test_mit_textbook_equivalence_relation_definition_is_selected():
    # Mathematics for Computer Science, PDF page 350 / printed page 341.
    sentence = (
        "A relation is an equivalence relation if it is reflexive, "
        "symmetric, and transitive."
    )
    evidence = find_context_evidence([sentence], "equivalence relation", [350])
    assert evidence == {"sentence": sentence, "page": 350}


def test_surjective_function_shows_related_property_evidence_without_standalone_definition():
    # MIT Mathematics for Computer Science, PDF page 100 / printed page 91.
    sentence = "Surjective when it has the one arrows in property."
    evidence = find_related_context_evidence([sentence], "surjective function", [100])
    assert evidence == {
        "term": "surjective",
        "sentence": sentence,
        "page": 100,
    }
    # A mention of a surjective function is not enough to create related evidence.
    incidental = "Just because there is a surjective function from A to B."
    assert find_related_context_evidence([incidental], "surjective function", [216]) == {
        "term": "", "sentence": "", "page": None
    }


def test_related_evidence_is_preserved_in_json_export():
    payload = json.loads(build_export(
        [{
            "name": "surjective function",
            "category": "Concept",
            "description": "",
            "related_definition_term": "surjective",
            "related_definition_evidence": "Surjective when it has the one arrows in property.",
            "related_definition_page": 100,
            "status": "pending",
        }],
        [],
        {"source_title": "MIT MCS"},
    ).decode("utf-8"))
    record = payload["entities"][0]
    assert record["related_definition_term"] == "surjective"
    assert record["related_definition_page"] == 100
    assert "Surjective when" in record["related_definition_evidence"]
