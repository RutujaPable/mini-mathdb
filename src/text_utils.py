"""Small text helpers shared by the extraction and database modules."""

from __future__ import annotations

import re
import unicodedata


def normalize_name(value: str) -> str:
    """Lowercase a name and collapse all whitespace to one space."""
    value = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", value).strip().casefold()


def normalize_text(value: str) -> str:
    """Perform light whitespace cleanup without rewriting mathematical text."""
    value = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("\u00ad", "")  # soft hyphen from PDF line wrapping
    value = re.sub(r"[\t\f\v ]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()
