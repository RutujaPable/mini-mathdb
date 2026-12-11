"""Build a single JSON export containing all reviewed entities and relationships."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any


def build_export(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    document_metadata: dict[str, Any],
) -> bytes:
    """Return a UTF-8 JSON document with source fields repeated on every record."""
    metadata_keys = ("source_title", "source_url", "source_author", "source_year")

    entity_records: list[dict[str, Any]] = []
    for item in entities:
        record = {
            "name": item.get("name"),
            "category": item.get("category"),
            "description": item.get("description"),
            "source_page": item.get("source_page"),
            "mention_context": item.get("mention_context"),
            "related_definition_term": item.get("related_definition_term"),
            "related_definition_evidence": item.get("related_definition_evidence"),
            "related_definition_page": item.get("related_definition_page"),
            "status": item.get("status", "pending"),
        }
        for key in metadata_keys:
            record[key] = item.get(key, document_metadata.get(key))
        entity_records.append(record)

    relationship_records: list[dict[str, Any]] = []
    for item in relationships:
        record = {
            "source": item.get("source"),
            "relationship": item.get("relationship"),
            "target": item.get("target"),
            "evidence": item.get("evidence"),
            "status": item.get("status", "pending"),
        }
        for key in metadata_keys:
            record[key] = item.get(key, document_metadata.get(key))
        relationship_records.append(record)

    payload = {
        "export_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "document": dict(document_metadata),
        "entities": entity_records,
        "relationships": relationship_records,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
