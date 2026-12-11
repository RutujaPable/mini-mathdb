"""Lightweight TextRank terminology extraction for mathematical documents.

The extractor ranks a curated set of mathematical terms actually present in the
source. Canonical names merge common wording variants so the same idea is not
proposed as multiple nodes. This is a terminology helper, not a mathematical
understanding system; candidates still need human review.
"""

from __future__ import annotations

import math
import re

import networkx as nx

from src.text_utils import normalize_name, normalize_text

TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "cannot", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "may", "me", "might", "more", "most",
    "must", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "us",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
    "yourself", "yourselves", "using", "used", "use", "one", "two", "three",
    "therefore", "thus", "let", "given", "suppose", "consider", "figure", "example",
    "mcs", "chapter", "section", "page", "problem", "problems", "exercise", "exercises",
    "solution", "following", "show", "prove", "proof", "definition", "defined",
}

RELATION_TERMS: tuple[str, ...] = (
    "binary relation",
    "equivalence relation",
    "strict partial order",
    "weak partial order",
    "partial order",
    "walk relation",
    "linear order",
    "product order",
    "identity relation",
    "inverse relation",
    "composition of relations",
    "reflexive",
    "symmetric",
    "antisymmetric",
    "transitive",
)

FUNCTION_AND_FOUNDATION_TERMS: tuple[str, ...] = (
    "function composition",
    "partial function",
    "total function",
    "cartesian product",
    "set builder notation",
    "power set",
    "domain",
    "codomain",
    "range",
    "inverse image",
    "subset",
    "injective function",
    "surjective function",
    "bijective function",
)

# Map wording variants to one node label. The canonical phrase is always
# returned to the caller, regardless of which variant appeared in the source.
TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "function composition": ("function composition", "composition of functions"),
    "set builder notation": ("set builder notation", "set-builder notation"),
}

# Narrow mappings for closely related mathematical properties. Evidence from
# these terms is displayed separately and never becomes the candidate's
# standalone description.
RELATED_DEFINITION_TERMS: dict[str, tuple[str, ...]] = {
    "surjective function": ("surjective",),
    "injective function": ("injective",),
    "bijective function": ("bijective",),
}


def _build_word_ranks(paragraphs: list[str]) -> dict[str, float]:
    """Run TextRank over a weighted word co-occurrence graph."""
    graph = nx.Graph()
    for paragraph in paragraphs:
        words = [
            match.group(0).casefold().strip("'-")
            for match in TOKEN_PATTERN.finditer(paragraph)
        ]
        meaningful = [word for word in words if len(word) > 2 and word not in STOPWORDS]
        for index, word in enumerate(meaningful):
            graph.add_node(word)
            for neighbour in meaningful[index + 1:index + 5]:
                if word == neighbour:
                    continue
                if graph.has_edge(word, neighbour):
                    graph[word][neighbour]["weight"] += 1.0
                else:
                    graph.add_edge(word, neighbour, weight=1.0)

    if not graph.nodes:
        return {}
    if graph.number_of_edges() == 0:
        return {word: 1.0 for word in graph.nodes}
    return nx.pagerank(graph, weight="weight", max_iter=200)


def _term_aliases(term: str) -> tuple[str, ...]:
    return TERM_ALIASES.get(term, (term,))


def _alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias).replace(r"\ ", r"[\s-]+")
    # Accept a plural noun ending without accepting arbitrary word fragments.
    final_word = alias.split()[-1].lower()
    plural_suffix = r"s?" if final_word not in {"reflexive", "symmetric", "antisymmetric", "transitive"} else ""
    return re.compile(rf"(?<!\w){escaped}{plural_suffix}(?!\w)", re.IGNORECASE)


def _matches_for_term(text: str, term: str) -> list[re.Match[str]]:
    matches: list[re.Match[str]] = []
    for alias in _term_aliases(term):
        matches.extend(_alias_pattern(alias).finditer(text))
    matches.sort(key=lambda match: (match.start(), -(match.end() - match.start())))
    # Prevent overlapping aliases from double-counting the same occurrence.
    unique: list[re.Match[str]] = []
    for match in matches:
        if any(match.start() < old.end() and match.end() > old.start() for old in unique):
            continue
        unique.append(match)
    return unique



def _score_term(term: str, count: int, ranks: dict[str, float]) -> float:
    alias_scores: list[float] = []
    for alias in _term_aliases(term):
        words = [word.casefold() for word in TOKEN_PATTERN.findall(alias)]
        alias_scores.append(sum(ranks.get(word, ranks.get(word.rstrip("s"), 0.0)) for word in words))
    word_score = max(alias_scores, default=0.0)
    return word_score * (1.0 + math.log1p(min(count, 12)) * 0.20)



def _is_embedded_only(text: str, term: str, all_terms: tuple[str, ...]) -> bool:
    """Avoid proposing 'partial order' when it occurs only inside longer orders."""
    short_matches = _matches_for_term(text, term)
    if not short_matches:
        return False
    longer_terms = [candidate for candidate in all_terms if len(candidate.split()) > len(term.split())]
    for match in short_matches:
        covered = False
        for longer in longer_terms:
            for long_match in _matches_for_term(text, longer):
                if long_match.start() <= match.start() and long_match.end() >= match.end():
                    covered = True
                    break
            if covered:
                break
        if not covered:
            return False
    return True


def extract_textrank_phrases(text: str, limit: int = 10) -> list[dict[str, float | str | int]]:
    """Return the highest-ranked supported vocabulary terms actually in the text.

    No fixed category quota is imposed. A source focused on relations should
    not receive weak function terms merely to fill a balanced-looking list.
    """
    if not text or limit <= 0:
        return []

    normalized = _strip_heading_lines(normalize_text(text))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    if not paragraphs:
        paragraphs = [normalized]
    ranks = _build_word_ranks(paragraphs)
    if not ranks:
        return []

    all_terms = RELATION_TERMS + FUNCTION_AND_FOUNDATION_TERMS
    found: list[dict[str, float | str | int]] = []
    for term in all_terms:
        matches = _matches_for_term(normalized, term)
        count = len(matches)
        if count == 0 or _is_embedded_only(normalized, term, all_terms):
            continue
        # Keep a term as a review candidate even when its definition is not
        # present in the document. It will remain reviewable with an empty
        # description and a separately labelled source mention.
        score = _score_term(term, count, ranks)
        found.append({"phrase": term, "score": float(score), "count": count})

    found.sort(
        key=lambda item: (
            float(item["score"]),
            int(item["count"]),
            len(str(item["phrase"])),
        ),
        reverse=True,
    )
    selected = found[:limit]
    # Determine whether the highest-ranked candidates have definition-like
    # evidence. Do this only for the shortlist, not every vocabulary term.
    for item in selected:
        item["has_definition"] = bool(find_context_sentence(normalized, str(item["phrase"])))
    selected.sort(
        key=lambda item: (
            bool(item.get("has_definition")),
            float(item["score"]),
            int(item["count"]),
        ),
        reverse=True,
    )
    return selected


def _looks_like_heading(line: str) -> bool:
    """Recognize short section headings, including numbered PDF headings."""
    value = line.strip()
    if not value or len(value) > 100:
        return False

    # Strip textbook section numbers before judging the words that follow.
    without_number = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s+", "", value)
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", without_number)
    if not 2 <= len(words) <= 9:
        return False

    # Full-sentence openings are not headings, even when they start with a
    # capital letter. Textbook section headings generally do not start this way.
    sentence_starters = {
        "a", "an", "the", "this", "that", "these", "those", "we", "let",
        "in", "for", "to", "on", "at", "from", "after", "before", "as",
        "if", "it", "there", "here", "when", "while", "because", "thus",
        "therefore", "suppose", "consider", "chapter", "section",
    }
    if words[0].casefold() in sentence_starters:
        return False

    # Definition/theorem labels and short title-case headings often lack a
    # terminal full stop. Do not require every word to be capitalized because
    # textbook headings commonly use sentence case ("Inverse relations").
    if re.match(r"^(?:Deﬁnition|Definition|Theorem|Lemma|Corollary|Proposition|Example)\b", without_number, re.I):
        return True
    if re.search(r"[.!?]$", without_number):
        return False
    return words[0][0].isupper()


def _strip_heading_lines(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        if _looks_like_heading(line):
            # Preserve a boundary where a section heading was removed. This
            # prevents a preceding formula from merging into the next paragraph.
            kept.append("")
        else:
            kept.append(line)
    return normalize_text("\n".join(kept))



def _has_question_or_transition(sentence: str) -> bool:
    """Reject questions, exercise prompts, and discourse fragments as definitions."""
    cleaned = sentence.strip()
    if not cleaned or "?" in cleaned:
        return True
    if re.match(
        r"^(?:(?:\([a-z0-9]+\)|\d+[.)])\s*)?"
        r"(?:how\s+many|how\s+much|what|which|who|whom|why|whether|"
        r"prove\s+that|show\s+that|verify\s+that|find\s+|determine\s+|"
        r"compute\s+|calculate\s+|on\s+the\s+other\s+hand|however|"
        r"nevertheless|for\s+example|for\s+instance|in\s+contrast|conversely)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return True
    return False


def _definition_quality(sentence: str, target_match: re.Match[str], phrase: str) -> int:
    """Score only sentence patterns that plausibly explain a term.

    This is intentionally conservative. A sentence such as "a linear order is
    not ..." or an exercise question mentioning an injective function must not
    become a concept definition merely because it contains "is" or "are".
    """
    if _has_question_or_transition(sentence):
        return 0

    before = sentence[:target_match.start()].strip()
    after = sentence[target_match.end():]
    tail = after.strip()

    # A term used as the object of a preposition is not the subject of the
    # definition sentence (e.g. "images ... under an equivalence relation are").
    if re.search(
        r"\b(?:of|under|to|with|for|from|by|whose|their|its)(?:\s+(?:a|an|the|this|that|some|any))?\s*$",
        before,
        re.IGNORECASE,
    ):
        return 0

    if re.search(r"\b(?:is|are)\s+the\s+same\b", tail, re.I):
        return 0

    # Explicitly reject negated and existential constructions before applying
    # the positive patterns below (e.g. "is not a linear order", "there are
    # injective functions", or "is there an ...?").
    if re.match(r"^(?:is|are)\s+(?:not|never|no|there|any|many|much)\b", tail, re.I):
        return 0
    if re.search(r"\b(?:not|never|no)\s+(?:a|an|the)?\s*$", before, re.I):
        return 0
    if re.search(r"\b(?:isn't|aren't|wasn't|weren't)\s+(?:a|an|the)?\s*$", before, re.I):
        return 0

    # "Being a linear order is ..." is a comparison/evaluation of a phrase,
    # not a definition of the concept itself.
    if re.search(r"\bbeing\s+(?:a|an|the)?\s*$", before, re.I):
        return 0

    # Strong definition/explanation verbs immediately after the term. Exclude
    # bare copular classifications that simply equate this term with another
    # known concept (e.g. "a binary relation is a weak partial order iff ...").
    copula_tail = re.search(
        r"\b(?:is|are)\s+(?:a|an|the)\s+(.+)$",
        tail,
        re.IGNORECASE,
    )
    copula_tail_is_another_classification = False
    if copula_tail:
        value = copula_tail.group(1)
        if re.search(r"\b(?:if|iff|exactly\s+when)\b", value, re.I):
            for known_term in RELATION_TERMS + FUNCTION_AND_FOUNDATION_TERMS:
                if normalize_name(known_term) == normalize_name(phrase):
                    continue
                known_match = _alias_pattern(known_term).match(value)
                if known_match and re.match(
                    r"\s*(?:if|iff|exactly\s+when)\b",
                    value[known_match.end():],
                    re.I,
                ):
                    copula_tail_is_another_classification = True
                    break
    # Some textbooks insert a single-letter relation/variable name after the
    # concept: "A binary relation, R, consists of ..." or
    # "The identity relation, Id_A, on A, is the equality relation".
    appositive_definition = bool(re.match(
        r"^\s*,\s*[A-Za-z][A-Za-z0-9_]*\s*,\s*"
        r"(?:(?:on|of|over)\s+[^.!?;]{1,45}?,\s*)?"
        r"(?:(?:is|are)\s+(?:a|an|the)|consists\s+of|maps|pairs|compares|contains)\b",
        tail,
        re.IGNORECASE,
    )) and not copula_tail_is_another_classification

    direct_definition = bool(
        re.match(
            r"^(?:is|are)\s+(?!(?:not|never|no|there|any|many|much)\b)"
            r"(?:a|an|the|the\s+set|the\s+collection|the\s+family|"
            r"one\s+of|characterized\s+by|characterised\s+by)\b|"
            r"^(?:means|denotes|refers\s+to|consists\s+of|is\s+defined\s+as|"
            r"are\s+defined\s+as|can\s+be\s+defined\s+as|is\s+called|"
            r"are\s+called|maps|pairs|compares|orders|reverses|swaps|contains|"
            r"applies|relates(?:\s+to)?|associates|assigns|corresponds\s+to)\b",
            tail,
            re.IGNORECASE,
        )
        and not copula_tail_is_another_classification
    ) or appositive_definition

    # A narrow qualifier rule handles phrases like "the Cartesian product of
    # A and B is the set ..." or "the domain of f is the set ...". Requiring a
    # preposition prevents the match from jumping across arbitrary clauses to
    # a later "is a" (a source of false descriptions in the previous version).
    qualified_definition = bool(re.match(
        r"^(?:of|on|over|from|for|between|among|in|under)\s+"
        r"(?:(?![,;:.!?])\b[\w'-]+\s+){0,5}"
        r"(?:is|are)\s+(?!(?:not|never|no|there|any|many|much)\b)"
        r"(?:a|an|the)\b",
        tail,
        re.IGNORECASE,
    )) and not copula_tail_is_another_classification and not re.search(
        r"\b(?:is|are)\s+the\s+same\s+as\b", tail, re.I
    )

    # Predicate-style definitions: "R is an equivalence relation if ...".
    classification = re.search(
        r"\b(?P<subject>[A-Za-z][A-Za-z0-9_]*)\s+(?:is|are)\s+(?:a|an|the)\s*$",
        before,
        re.IGNORECASE,
    )
    predicate_copula = bool(re.search(r"\b(?:is|are)\s+(?:a|an|the)\s*$", before, re.I))
    predicate_definition = bool(
        (classification or predicate_copula)
        and (not classification or classification.group("subject").casefold() not in {
            "there", "here", "it", "this", "that", "one", "someone",
            "something", "anyone", "everyone", "nobody",
        })
        and re.match(r"^(?:if|iff|exactly\s+when|whenever|provided\s+that)\b", tail, re.I)
    )

    # A concept may be introduced as the object of a naming construction:
    # "If a function is defined on every element of its domain, it is called
    # a total function." In this case the explanation is before the term, not
    # after it, so a tail-only length check would incorrectly discard it.
    named_cue = re.search(
        r"\b(?:is|are|was|were)\s+(?:called|known\s+as|defined\s+as)"
        r"\s+(?:a|an|the)?\s*$",
        before,
        re.IGNORECASE,
    )
    named_definition = bool(re.search(
        r"\b(?:called|known\s+as|defined\s+as)\s+(?:a|an|the)?\s*$",
        before,
        re.IGNORECASE,
    ))
    named_prefix = before[:named_cue.start()].strip() if named_cue else ""
    named_definition_has_context = (
        named_definition
        and len(TOKEN_PATTERN.findall(named_prefix)) >= 5
        and not _has_question_or_transition(sentence)
    )

    # Explanatory glosses often follow the term rather than define it with
    # "is": "functions may be partial functions, meaning that ...". Accept
    # this only when the term is the complement of a clear be-verb and the
    # sentence contains a real explanatory clause.
    meaning_gloss = bool(re.match(
        r"^\s*,?\s*(?:meaning(?:\s+that)?|which\s+means(?:\s+that)?|"
        r"in\s+other\s+words|that\s+is|i\.e\.)\b",
        tail,
        re.IGNORECASE,
    ))
    gloss_subject = bool(re.search(
        r"\b(?:may|can|could|might|must|will|would|is|are|was|were)\s+be\s*$",
        before,
        re.IGNORECASE,
    ))
    gloss_definition = (
        meaning_gloss
        and gloss_subject
        and len(TOKEN_PATTERN.findall(tail)) >= 5
    )

    # A definition must contain explanatory material either after the term,
    # or before it for a valid "is called ..." naming construction. This
    # prevents fragments such as "A partial order is." becoming descriptions.
    has_explanatory_material = (
        len(TOKEN_PATTERN.findall(tail)) >= 3
        or named_definition_has_context
    )
    if not has_explanatory_material:
        return 0

    if named_definition_has_context:
        return 12
    if gloss_definition:
        return 11
    if direct_definition:
        return 10
    if qualified_definition:
        return 9
    if predicate_definition:
        return 8
    if named_definition:
        return 7
    return 0


def _coerce_paragraphs(text_or_paragraphs: str | list[str]) -> list[str]:
    if isinstance(text_or_paragraphs, str):
        return [part.strip() for part in re.split(r"\n\s*\n", normalize_text(text_or_paragraphs)) if part.strip()]
    return [normalize_text(part) for part in text_or_paragraphs if str(part).strip()]


def _context_sentences_with_pages(
    text_or_paragraphs: str | list[str],
    paragraph_pages: list[int | None] | None = None,
) -> list[tuple[str, int | None]]:
    paragraphs = _coerce_paragraphs(text_or_paragraphs)
    page_map = paragraph_pages or []
    cleaned: list[tuple[str, int | None]] = []
    for index, paragraph in enumerate(paragraphs):
        page = page_map[index] if index < len(page_map) else None
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        lines = [line for line in lines if not _looks_like_heading(line)]
        if lines:
            cleaned.append((normalize_text(" ".join(lines)), page))

    # PDF text blocks sometimes split a sentence before a formula or a short
    # continuation. Rejoin only short fragments with strong continuation
    # endings; this prevents ordinary paragraphs from being merged together.
    merged: list[tuple[str, int | None]] = []
    continuation_end = re.compile(
        r"\b(?:where|which|that|because|if|iff|namely|as\s+follows|"
        r"defined\s+as|consists\s+of|called)$",
        re.IGNORECASE,
    )
    for paragraph, page in cleaned:
        if merged:
            previous_text, previous_page = merged[-1]
            previous_words = len(TOKEN_PATTERN.findall(previous_text))
            current_words = len(TOKEN_PATTERN.findall(paragraph))
            same_page_or_unknown = page == previous_page or page is None or previous_page is None
            should_join = (
                same_page_or_unknown
                and previous_words <= 55
                and current_words <= 30
                and continuation_end.search(previous_text.rstrip(" ,;:")) is not None
                and not re.search(r"[.!?]$", previous_text.rstrip())
            )
            if should_join:
                merged[-1] = (f"{previous_text.rstrip()} {paragraph.lstrip()}", previous_page)
                continue
        merged.append((paragraph, page))

    output: list[tuple[str, int | None]] = []
    for paragraph, page in merged:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", paragraph):
            candidate = sentence.strip()
            if candidate:
                output.append((candidate, page))
    return output


def find_context_evidence(
    text_or_paragraphs: str | list[str],
    phrase: str,
    paragraph_pages: list[int | None] | None = None,
) -> dict[str, str | int | None]:
    """Return a supported definition sentence and its PDF page, if found."""
    if not phrase:
        return {"sentence": "", "page": None}

    aliases = TERM_ALIASES.get(phrase.casefold(), (phrase,))
    patterns = [_alias_pattern(alias) for alias in aliases]
    target_pattern = re.compile("|".join(f"(?:{pattern.pattern})" for pattern in patterns), re.I)
    matching: list[tuple[int, int, int, str, int | None]] = []

    for sentence, page in _context_sentences_with_pages(text_or_paragraphs, paragraph_pages):
        matches = list(target_pattern.finditer(sentence))
        if normalize_name(phrase) == "partial order":
            matches = [
                match for match in matches
                if not re.search(
                    r"\b(?:strict|weak)\s+$",
                    sentence[max(0, match.start() - 12):match.start()],
                    re.I,
                )
            ]
        for match in matches:
            quality = _definition_quality(sentence, match, phrase)
            if quality <= 0:
                continue
            word_count = len(TOKEN_PATTERN.findall(sentence))
            if word_count < 5 or word_count > 65:
                continue
            complete = int(bool(re.search(r"[.!?]$", sentence)))
            matching.append((quality, complete, -word_count, sentence, page))

    if not matching:
        return {"sentence": "", "page": None}
    matching.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    selected = matching[0]
    cleaned = re.sub(r"^\s*\d{1,2}(?=[A-Z])", "", selected[3]).strip()
    return {"sentence": cleaned, "page": selected[4]}


def find_related_context_evidence(
    text_or_paragraphs: str | list[str],
    phrase: str,
    paragraph_pages: list[int | None] | None = None,
) -> dict[str, str | int | None]:
    """Find explicitly stated evidence for a mapped related property.

    For example, a textbook may define "surjective" as a relation property,
    while the extracted candidate is "surjective function". Return that
    evidence separately; do not treat it as a standalone definition of the
    candidate phrase.
    """
    related_terms = RELATED_DEFINITION_TERMS.get(normalize_name(phrase), ())
    if not related_terms:
        return {"term": "", "sentence": "", "page": None}

    sentences = _context_sentences_with_pages(text_or_paragraphs, paragraph_pages)
    for related_term in related_terms:
        pattern = _alias_pattern(related_term)
        matches: list[tuple[int, int, str, int | None]] = []
        for sentence, page in sentences:
            if _has_question_or_transition(sentence):
                continue
            for match in pattern.finditer(sentence):
                tail = sentence[match.end():]
                # The source's explicit property form is "surjective when ...".
                if not re.match(r"^\s+(?:when|if)\b", tail, re.IGNORECASE):
                    continue
                if len(TOKEN_PATTERN.findall(tail)) < 4:
                    continue
                complete = int(bool(re.search(r"[.!?]$", sentence.strip())))
                matches.append((complete, -len(TOKEN_PATTERN.findall(sentence)), sentence, page))
        if matches:
            matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
            selected = matches[0]
            return {"term": related_term, "sentence": selected[2].strip(), "page": selected[3]}

    return {"term": "", "sentence": "", "page": None}


def find_mention_evidence(
    text_or_paragraphs: str | list[str],
    phrase: str,
    paragraph_pages: list[int | None] | None = None,
) -> dict[str, str | int | None]:
    """Return the first short sentence that mentions a term, without calling it a definition."""
    if not phrase:
        return {"sentence": "", "page": None}
    aliases = TERM_ALIASES.get(phrase.casefold(), (phrase,))
    patterns = [_alias_pattern(alias) for alias in aliases]
    target_pattern = re.compile("|".join(f"(?:{pattern.pattern})" for pattern in patterns), re.I)
    mentions: list[tuple[int, int, str, int | None]] = []

    for sentence, page in _context_sentences_with_pages(text_or_paragraphs, paragraph_pages):
        if not target_pattern.search(sentence):
            continue
        words = len(TOKEN_PATTERN.findall(sentence))
        if words < 3:
            continue
        # Prefer concise source context. Questions and exercises are allowed
        # here because this field is explicitly labelled as a mention, not a
        # definition.
        mentions.append((int("?" in sentence), words, sentence, page))

    if not mentions:
        return {"sentence": "", "page": None}
    mentions.sort(key=lambda item: (item[0], item[1]))
    return {"sentence": mentions[0][2], "page": mentions[0][3]}


def find_context_sentence(text: str, phrase: str) -> str:
    """Backward-compatible helper returning only a supported definition sentence."""
    return str(find_context_evidence(text, phrase).get("sentence", ""))
