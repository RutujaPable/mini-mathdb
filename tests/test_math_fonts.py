from src.math_fonts import decode_span, line_text_from_spans, tidy_math


def span(font, text, y=100.0, size=10.9):
    return {"font": font, "text": text, "size": size, "origin": (0.0, y)}


def test_symbol_font_is_decoded_but_text_font_is_not():
    assert decode_span("MT2SYT", " D ") == " = "
    assert decode_span("ABCDEF+MT2SYT", "2") == "∈"  # subset prefix is stripped
    assert decode_span("NimbusRomNo9L-Regu", "D2W") == "D2W"  # real letters untouched


def test_ligatures_fixed_everywhere():
    assert decode_span("NimbusRomNo9L-Regu", "deﬁned ﬂow") == "defined flow"


def test_line_with_math_fonts():
    spans = [
        span("MT2MIT", "f"), span("MT2MIT", ".x/"), span("MT2SYT", " WWD"),
        span("MT2MIT", " x"), span("MT2MIS", "2", y=96.8, size=8.0),
    ]
    assert line_text_from_spans(spans) == "f(x) ::= x^2"


def test_subscript_and_not_in():
    spans = [span("MT2MIT", "f"), span("MT2MIS", "1", y=101.6, size=8.0), span("MT2MIT", ".x/")]
    assert line_text_from_spans(spans) == "f_1(x)"
    spans = [span("MT2MIT", "T"), span("MT2SYT", " 62 "), span("MT2MIT", "A")]
    assert line_text_from_spans(spans) == "T ∉ A"


def test_ellipsis_cleanup():
    assert tidy_math("f0, 1, 2, . . . g") == "f0, 1, 2, … g"
