"""PDF and HTML text extraction for the MVP."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import re
from typing import Any

from bs4 import BeautifulSoup
import pymupdf

from src.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES
from src.math_fonts import line_text_from_spans
from src.text_utils import normalize_name, normalize_text


@dataclass
class DocumentResult:
    filename: str
    source_title: str
    text: str
    paragraphs: list[str]
    paragraph_pages: list[int | None] = field(default_factory=list)
    source_url: str | None = None
    source_author: str | None = None
    source_year: int | None = None
    unreadable_pages: int = 0
    total_pages: int | None = None
    warnings: list[str] = field(default_factory=list)


def _split_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _pdf_metadata_year(metadata: dict[str, Any]) -> int | None:
    """Use explicit publication/date metadata, not a file's creation timestamp."""
    for key in ("year", "publicationyear", "publication_year", "date"):
        value = metadata.get(key)
        if value:
            match = re.search(r"\b(19\d{2}|20\d{2})\b", str(value))
            if match:
                return int(match.group(1))
    return None


def _pdf_page_line_groups(page: pymupdf.Page) -> list[list[tuple[str, float, float]]]:
    """Return text lines grouped by PDF text block, with their vertical positions."""
    groups: list[list[tuple[str, float, float]]] = []
    page_dict = page.get_text("dict", sort=True)

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: list[tuple[str, float, float]] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = line_text_from_spans(spans).strip()
            if not line_text:
                continue
            boxes = [span.get("bbox") for span in spans if span.get("bbox")]
            if boxes:
                y0 = min(float(box[1]) for box in boxes)
                y1 = max(float(box[3]) for box in boxes)
            else:
                y0, y1 = float(block["bbox"][1]), float(block["bbox"][3])
            lines.append((line_text, y0, y1))
        if lines:
            groups.append(lines)
    return groups


def _header_signature(line: str) -> str:
    """Normalize changing page numbers so repeated running headers still match."""
    value = normalize_name(line)
    value = re.sub(r"\d+", "#", value)
    return value


def _is_page_number(line: str) -> bool:
    value = line.strip()
    return bool(
        re.fullmatch(r"(?:\d{1,4}|[ivxlcdm]{1,8}|[-–—]\s*\d{1,4}\s*[-–—])", value, re.I)
        or re.fullmatch(r"page\s+\d{1,4}", value, re.I)
    )


def _is_known_running_header(line: str) -> bool:
    value = line.strip()
    return bool(
        re.search(r"\bpage\s+\d+\s*[—–-]\s*#\s*\d+\b", value, re.I)
        or re.fullmatch(r"mcs\s*[—–-].*", value, re.I)
    )


def _remove_repeated_pdf_margins(
    page_groups: list[list[list[tuple[str, float, float]]]],
    page_heights: list[float],
) -> tuple[list[str], int]:
    """Remove only obvious page numbers and repeated text in page margins.

    Repeated text is removed only when the same normalized line appears in a
    top/bottom margin on at least two pages. This avoids dropping ordinary
    headings that happen to occur once.
    """
    margin_counts: Counter[str] = Counter()
    for groups, page_height in zip(page_groups, page_heights):
        seen_on_page: set[str] = set()
        for group in groups:
            for line, y0, y1 in group:
                in_margin = y0 <= page_height * 0.09 or y1 >= page_height * 0.91
                if not in_margin or len(line) > 120 or not re.search(r"[A-Za-z]", line):
                    continue
                signature = _header_signature(line)
                if signature:
                    seen_on_page.add(signature)
        margin_counts.update(seen_on_page)

    required_repeats = max(2, ceil(len(page_groups) * 0.6)) if len(page_groups) > 1 else 2
    repeated_signatures = {
        signature for signature, count in margin_counts.items()
        if count >= required_repeats
    }

    cleaned_pages: list[str] = []
    removed_count = 0
    for groups, page_height in zip(page_groups, page_heights):
        cleaned_blocks: list[str] = []
        for group in groups:
            kept_lines: list[str] = []
            for line, y0, y1 in group:
                in_margin = y0 <= page_height * 0.09 or y1 >= page_height * 0.91
                remove = _is_known_running_header(line)
                if in_margin and _is_page_number(line):
                    remove = True
                if in_margin and _header_signature(line) in repeated_signatures:
                    remove = True
                if remove:
                    removed_count += 1
                    continue
                kept_lines.append(line)
            if kept_lines:
                cleaned_blocks.append("\n".join(kept_lines))
        cleaned_pages.append(normalize_text("\n\n".join(cleaned_blocks)))

    return cleaned_pages, removed_count


def _source_title(filename: str, metadata_title: Any = None) -> str:
    title = str(metadata_title or "").strip()
    if title and title.casefold() not in {"untitled", "unknown", "none"}:
        return title
    return Path(filename).stem


def extract_pdf(filename: str, file_bytes: bytes) -> DocumentResult:
    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"This PDF could not be opened: {exc}") from exc

    unreadable_pages = 0
    metadata: dict[str, Any] = {}
    page_groups: list[list[list[tuple[str, float, float]]]] = []
    page_heights: list[float] = []
    page_numbers: list[int] = []

    try:
        total_pages = len(pdf)
        metadata = pdf.metadata or {}
        for page_number, page in enumerate(pdf, start=1):
            try:
                page_groups.append(_pdf_page_line_groups(page))
                page_heights.append(float(page.rect.height))
                page_numbers.append(page_number)
            except Exception as exc:  # continue with the remaining pages
                unreadable_pages += 1
                print(f"Could not read PDF page {page_number}: {exc}")
    finally:
        pdf.close()

    cleaned_pages, removed_margin_lines = _remove_repeated_pdf_margins(page_groups, page_heights)
    combined = normalize_text("\n\n".join(page for page in cleaned_pages if page))
    paragraphs: list[str] = []
    paragraph_pages: list[int | None] = []
    for page_number, page_text in zip(page_numbers, cleaned_pages):
        page_paragraphs = _split_paragraphs(page_text)
        paragraphs.extend(page_paragraphs)
        paragraph_pages.extend([page_number] * len(page_paragraphs))
    warnings: list[str] = []
    if unreadable_pages:
        warnings.append(f"Skipped {unreadable_pages} unreadable PDF page(s).")
    if removed_margin_lines:
        warnings.append("Removed obvious page numbers and repeated page headers/footers.")

    if not paragraphs:
        raise ValueError(
            "Unable to extract readable text from this PDF. It may be scanned or image-only. "
            "Please upload a text-based PDF or an HTML file."
        )

    author = str(metadata.get("author") or "").strip() or None
    year = _pdf_metadata_year(metadata)
    return DocumentResult(
        filename=filename,
        source_title=_source_title(filename, metadata.get("title")),
        text=combined,
        paragraphs=paragraphs,
        paragraph_pages=paragraph_pages,
        source_author=author,
        source_year=year,
        unreadable_pages=unreadable_pages,
        total_pages=total_pages,
        warnings=warnings,
    )


def _html_metadata(soup: BeautifulSoup) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for tag in soup.find_all("meta"):
        key = (tag.get("name") or tag.get("property") or tag.get("itemprop") or "").strip().lower()
        content = (tag.get("content") or "").strip()
        if key and content:
            metadata[key] = content
    return metadata


def extract_html(filename: str, file_bytes: bytes) -> DocumentResult:
    try:
        html = file_bytes.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
    except Exception as exc:
        raise ValueError(f"This HTML file could not be read: {exc}") from exc

    for tag in soup(["script", "style", "noscript", "template", "svg", "canvas", "nav", "footer", "aside", "form"]):
        tag.decompose()
    for tag in soup.select('[aria-hidden="true"], [role="navigation"], [role="complementary"]'):
        tag.decompose()

    metadata = _html_metadata(soup)
    canonical = soup.find("link", rel=lambda value: value and "canonical" in value)
    canonical_url = canonical.get("href", "").strip() if canonical else ""
    source_url = (
        canonical_url
        or metadata.get("og:url")
        or metadata.get("citation_public_url")
        or None
    )
    author = metadata.get("author") or metadata.get("citation_author") or metadata.get("dc.creator")
    date_value = (
        metadata.get("citation_publication_date")
        or metadata.get("article:published_time")
        or metadata.get("dc.date")
        or metadata.get("date")
        or ""
    )
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", date_value)
    year = int(year_match.group(1)) if year_match else None

    # Prefer the main article body when present. Otherwise use the main page
    # region, then the document body as a fallback.
    content_root = soup.find("article") or soup.find("main") or soup.body or soup
    raw_text = content_root.get_text(separator="\n\n", strip=True)
    clean_text = normalize_text(raw_text)
    paragraphs = _split_paragraphs(clean_text)
    if not paragraphs:
        raise ValueError("This HTML file contains no readable text.")

    title = (
        metadata.get("og:title")
        or metadata.get("twitter:title")
        or (soup.title.get_text(" ", strip=True) if soup.title else "")
        or (content_root.find("h1").get_text(" ", strip=True) if content_root.find("h1") else "")
    )
    return DocumentResult(
        filename=filename,
        source_title=_source_title(filename, title),
        text=clean_text,
        paragraphs=paragraphs,
        paragraph_pages=[None] * len(paragraphs),
        source_url=source_url,
        source_author=author,
        source_year=year,
    )


def extract_document(
    filename: str,
    file_bytes: bytes,
    enforce_upload_limit: bool = True,
) -> DocumentResult:
    """Extract text from a single PDF or HTML document."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a PDF or HTML file only.")
    if enforce_upload_limit and len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File size exceeds the 5 MB limit. Please upload a smaller document.")
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if suffix == ".pdf":
        return extract_pdf(filename, file_bytes)
    return extract_html(filename, file_bytes)
