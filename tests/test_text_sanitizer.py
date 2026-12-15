from src.text_sanitizer import FUNPAY_MAX_LENGTH, FUNPAY_MAX_LINES, sanitize_for_funpay


def test_strip_markdown_and_links():
    raw = "### Привет!\nВот **важно**: используйте `код` и [сайт](https://example.com)\n* пункт 1"
    cleaned = sanitize_for_funpay(raw)
    assert "**" not in cleaned
    assert "###" not in cleaned
    assert "`" not in cleaned
    assert "сайт (https://example.com)" in cleaned
    assert "- пункт 1" in cleaned


def test_enforces_max_lines_and_length():
    raw = "\n".join(f"Строка {i}" for i in range(30))
    cleaned = sanitize_for_funpay(raw)
    assert len(cleaned.splitlines()) <= FUNPAY_MAX_LINES

    huge = "слово " * 600
    clamped = sanitize_for_funpay(huge)
    assert len(clamped) <= FUNPAY_MAX_LENGTH
    assert clamped.endswith("...")


def test_wraps_overlong_words():
    long_token = "A" * 200
    cleaned = sanitize_for_funpay(long_token)
    assert all(len(w) <= 160 for w in cleaned.split())
