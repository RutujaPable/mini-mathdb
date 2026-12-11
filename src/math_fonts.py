"""Decode math symbols from PDFs whose math fonts use non-Unicode encodings.

Some TeX-produced PDFs (notably the MIT OCW 6.042J textbook, which uses the
MathTime Pro 2 fonts) store a symbol such as "∈" under the code of an ordinary
character like "2". Plain text extraction therefore yields "x 2 A" and "f W A ! B".
Because the same characters are also normal letters in text fonts, the decoding is
applied per font, never globally.

Only the glyphs verified against the textbook are mapped. Fonts and glyphs that are
not listed are left unchanged, so other PDFs are not made worse, only not improved.
"""

from __future__ import annotations

import re

# --- per-font glyph tables (verified against context in the textbook) -------------

_MT2SYT = {  # math symbols
    "D": "=", "W": ":", "2": "∈", "…": "∉", "6": "\x00NOT", "f": "{", "g": "}",
    "C": "+", "#": "−", "!": "→", "[": "∪", "\\": "∩", "✓": "⊆", "⇢": "⊂",
    "⇥": "×", "&": "≥", "": "≤", ";": "∅", "j": "|", "p": "√", "9": "∃",
    "ı": "∘", "h": "⟨", "i": "⟩", "✏": "",
}
_MT2MIT = {  # math italic: letters stay letters, punctuation was shifted
    ".": "(", "/": ")", ";": ",", ":": ".", "=": "/", "#": "λ", "`": "ℓ", "⇡": "π",
    "Œ": "[", "ç": "]",
}
_MT2MIS = {".": "(", "/": ")", ";": ",", ":": ".", "=": "/", "#": "λ"}  # script size
_MT2SYS = {"C": "+", "!": "−", "⇤": "*", "j": "|"}  # script-size symbols
_MSBM10 = {"N": "ℕ", "Z": "ℤ", "Q": "ℚ", "R": "ℝ", "C": "ℂ"}
_MT2EXA = {"„": "", "ƒ": "", "‚": "", "…": ""}  # large brace pieces

FONT_TABLES: dict[str, dict[str, str]] = {
    "MT2SYT": _MT2SYT,
    "MT2MIT": _MT2MIT,
    "MT2MIS": _MT2MIS,
    "MT2SYS": _MT2SYS,
    "MSBM10": _MSBM10,
    "MT2EXA": _MT2EXA,
}
# Script-size fonts: spans in them are superscripts or subscripts.
SCRIPT_FONTS = {"MT2MIS", "MT2SYS"}

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


def fix_ligatures(text: str) -> str:
    for src, dst in LIGATURES.items():
        text = text.replace(src, dst)
    return text


def font_family(font_name: str) -> str:
    """'ABCDEF+MT2SYT' -> 'MT2SYT' (strip the subset prefix)."""
    return str(font_name or "").split("+")[-1]


def decode_span(font_name: str, text: str, script: str = "") -> str:
    """Decode one span. `script` is '^' or '_' for raised / lowered script text."""
    family = font_family(font_name)
    table = FONT_TABLES.get(family)
    if table:
        text = "".join(table.get(ch, ch) for ch in text)
    text = fix_ligatures(text)
    if script and text.strip():
        inner = text.strip()
        text = f"{script}{inner}" if len(inner) == 1 else f"{script}{{{inner}}}"
    return text


def tidy_math(text: str) -> str:
    """Final cleanups after span decoding."""
    text = text.replace("\x00NOT∈", "∉").replace("\x00NOT=", "≠").replace("\x00NOT", "")
    text = re.sub(r"(?:\.\s){2,}\.", "…", text)  # ". . ." from ": : :"
    return text


def line_text_from_spans(spans: list[dict]) -> str:
    """Join the spans of one line, decoding math fonts and marking sub/superscripts.

    A script-size span is a superscript if it sits above the closest preceding
    full-size span, a subscript if it sits below it.
    """
    sizes = [float(s.get("size", 0) or 0) for s in spans if str(s.get("text", "")).strip()]
    max_size = max(sizes) if sizes else 0.0
    last_full_y: float | None = None
    first_full_y: float | None = None
    for span in spans:  # first full-size span, used when a script span comes first
        if span.get("origin") and float(span.get("size", 0) or 0) >= 0.9 * max_size and str(span.get("text", "")).strip():
            first_full_y = float(span["origin"][1])
            break

    parts: list[str] = []
    for span in spans:
        text = str(span.get("text", ""))
        size = float(span.get("size", 0) or 0)
        origin = span.get("origin")
        script = ""
        if origin and size >= 0.9 * max_size and text.strip():
            last_full_y = float(origin[1])
        if font_family(span.get("font", "")) in SCRIPT_FONTS and origin:
            ref = last_full_y if last_full_y is not None else first_full_y
            if ref is not None:
                delta = float(origin[1]) - ref
                script = "^" if delta < -1.0 else "_" if delta > 1.0 else ""
        parts.append(decode_span(span.get("font", ""), text, script))
    return tidy_math("".join(parts))


