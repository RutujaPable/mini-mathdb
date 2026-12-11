"""Conservative, sentence-level relationship candidate extraction."""

from __future__ import annotations

import re
from typing import Any

from src.config import RELATIONSHIP_TYPES
from src.text_utils import normalize_name

# Patterns are deliberately explicit. A candidate is proposed only when one
# sentence names exactly two supplied entities around the relationship cue.
RELATIONSHIP_PHRASES: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    (re.compile(r"\bimplies\b", re.IGNORECASE), "IMPLIES", False),
    # Only an explicit natural-language assertion is accepted here. "iff"
    # and "if and only if" often connect propositions/conditions rather than
    # the named concept entities found by this lightweight extractor.
    (
        re.compile(r"\b(?:is|are)\s+equivalent\s+to\b", re.IGNORECASE),
        "EQUIVALENT_TO",
        False,
    ),
    (re.compile(r"\bhas\s+(?:an?\s+)?example\b", re.IGNORECASE), "HAS_EXAMPLE", False),
    (re.compile(r"\bis\s+(?:an?\s+)?example\s+of\b", re.IGNORECASE), "HAS_EXAMPLE", True),
    (re.compile(r"\bhas\s+(?:an?\s+)?proof\b", re.IGNORECASE), "HAS_PROOF", False),
    (re.compile(r"\bhas\s+(?:a\s+)?definition\b", re.IGNORECASE), "HAS_DEFINITION", False),
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
_NEGATED_OR_UNCERTAIN = re.compile(
    r"\b(?:not|never|no|may|might|could|can|cannot|does\s+not|do\s+not|"
    r"doesn't|don't|isn't|aren't|is\s+not|are\s+not)\b",
    re.IGNORECASE,
)


def _entity_occurrences(sentence: str, entity_names: list[str]) -> list[tuple[int, int, str]]:
    occurrences: list[tuple[int, int, str]] = []
    for name in entity_names:
        if not name.strip():
            continue
        escaped = re.escape(name.strip()).replace(r"\ ", r"\s+")
        pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(sentence):
            occurrences.append((match.start(), match.end(), name))

    # Prefer the longest match for overlapping names, e.g. 'strict partial order'
    # over 'partial order'.
    occurrences.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    filtered: list[tuple[int, int, str]] = []
    for item in occurrences:
        if any(item[0] < old[1] and item[1] > old[0] for old in filtered):
            continue
        filtered.append(item)
    return sorted(filtered, key=lambda item: item[0])


def _sentences(paragraph: str) -> list[str]:
    # Newlines are useful boundaries for HTML and many PDF extractors. Sentence
    # punctuation remains the primary split so wrapped PDF lines can be joined.
    pieces: list[str] = []
    for line_group in re.split(r"\n\s*\n", paragraph):
        joined = re.sub(r"(?<!\n)\n(?!\n)", " ", line_group)
        pieces.extend(part.strip() for part in _SENTENCE_SPLIT.split(joined) if part.strip())
    return pieces



def _word_gap(text: str, start: int, end: int) -> int:
    """Count intervening words between an entity and a relationship cue."""
    if end <= start:
        return 0
    return len(re.findall(r"\b[\w'-]+\b", text[start:end]))


def _is_direct_assertion(
    sentence: str,
    phrase_match: re.Match[str],
    occurrences: list[tuple[int, int, str]],
) -> bool:
    """Reject distant/co-occurrence matches and cross-clause pairings."""
    before = [item for item in occurrences if item[1] <= phrase_match.start()]
    after = [item for item in occurrences if item[0] >= phrase_match.end()]
    if not before or not after:
        return False

    left = before[-1]
    right = after[0]
    # A cue should connect nearby mentions, not concepts separated by a long
    # explanatory phrase or a clause boundary.
    if _word_gap(sentence, left[1], phrase_match.start()) > 6:
        return False
    if _word_gap(sentence, phrase_match.end(), right[0]) > 6:
        return False
    if re.search(r"[,;:]", sentence[left[1]:phrase_match.start()]):
        return False
    if re.search(r"[,;:]", sentence[phrase_match.end():right[0]]):
        return False
    return True


def combine_entity_names(
    existing_entity_names: list[str],
    document_entity_names: list[str],
) -> list[str]:
    """Combine graph and current-document names without case/space duplicates."""
    unique_names: dict[str, str] = {}
    for name in [*existing_entity_names, *document_entity_names]:
        cleaned = str(name or "").strip()
        key = normalize_name(cleaned)
        if key:
            unique_names.setdefault(key, cleaned)
    return list(unique_names.values())


def extract_relationship_candidates(
    paragraphs: list[str],
    existing_entity_names: list[str],
    source_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return pending candidates only for short, explicit textual assertions.

    ``existing_entity_names`` is retained for compatibility, but callers pass
    the union of concepts already in the bundled graph and concepts extracted from the
    current document. 

    Important limitation: the sentence is evidence that the source makes a
    claim, not proof that the mathematical claim is correct. Candidates stay
    pending for human review.
    """
    metadata = source_metadata or {}
    unique_names: dict[str, str] = {}
    for name in existing_entity_names:
        if name and normalize_name(name):
            unique_names.setdefault(normalize_name(name), name)
    names = list(unique_names.values())
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for paragraph in paragraphs:
        for sentence in _sentences(paragraph):
            # Very long extracted fragments are often several PDF sentences
            # accidentally joined together. Do not infer graph edges from them.
            if len(re.findall(r"\b[\w'-]+\b", sentence)) > 45:
                continue
            relation_matches = []
            for pattern, relationship_type, reverse in RELATIONSHIP_PHRASES:
                for phrase_match in pattern.finditer(sentence):
                    relation_matches.append((phrase_match, relationship_type, reverse))
            # Multiple cues in one sentence make endpoint assignment ambiguous.
            if len(relation_matches) != 1:
                continue
            phrase_match, relationship_type, reverse = relation_matches[0]
            if relationship_type not in RELATIONSHIP_TYPES:
                continue

            # A negation or modal anywhere in the sentence makes the assertion
            # unsuitable for automatic relationship proposal.
            if _NEGATED_OR_UNCERTAIN.search(sentence):
                continue

            occurrences = _entity_occurrences(sentence, names)
            distinct_entities = {normalize_name(item[2]) for item in occurrences}
            if len(distinct_entities) != 2:
                continue
            if not _is_direct_assertion(sentence, phrase_match, occurrences):
                continue

            before = [item for item in occurrences if item[1] <= phrase_match.start()]
            after = [item for item in occurrences if item[0] >= phrase_match.end()]
            if not before or not after:
                continue

            left_entity = before[-1][2]
            right_entity = after[0][2]
            if normalize_name(left_entity) == normalize_name(right_entity):
                continue
            source, target = (right_entity, left_entity) if reverse else (left_entity, right_entity)

            key = (normalize_name(source), relationship_type, normalize_name(target))
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "source": source,
                "relationship": relationship_type,
                "target": target,
                "evidence": sentence,
                "status": "pending",
                "selected": False,
                "source_title": metadata.get("source_title"),
                "source_url": metadata.get("source_url"),
                "source_author": metadata.get("source_author"),
                "source_year": metadata.get("source_year"),
            })

    return results

