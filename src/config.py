"""Application constants."""

from __future__ import annotations

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_MB = 5
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".html", ".htm"}
RELATIONSHIP_TYPES = (
    "IMPLIES",
    "EQUIVALENT_TO",
    "SPECIAL_CASE_OF",
    "HAS_PROPERTY",
    "SHARES_PROPERTIES_WITH",
    "HAS_PROOF",
    "HAS_EXAMPLE",
    "HAS_DEFINITION",
    "PROVES",
    "PROGRESS_ON",
    "BUILDS_ON",
    "VERIFIES",
    "FORMALIZES",
    "RELATED_TO",
)
SEED_GRAPH_PATH = APP_ROOT / "data" / "seed_graph.json"
