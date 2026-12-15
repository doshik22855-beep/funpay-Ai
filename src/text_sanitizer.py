"""Sanitize AI-generated replies to comply with FunPay chat constraints."""

from __future__ import annotations

import re

FUNPAY_MAX_LENGTH = 2000
FUNPAY_MAX_LINES = 20
FUNPAY_MAX_WORD_LENGTH = 160


def _strip_markdown(text: str) -> str:
    """Remove Markdown syntax that looks raw in FunPay plain-text chat."""
    # Convert [label](url) to "label (url)"
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    # Remove bold/italic/strikethrough/code markers
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove markdown headings at line starts
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)
    # Normalize bullet markers "* " to "- "
    text = re.sub(r"(?m)^\s*\*\s+", "- ", text)
    return text


def _wrap_long_words(text: str, max_word_len: int = FUNPAY_MAX_WORD_LENGTH) -> str:
    """Break overly long tokens so FunPay never rejects the message."""
    lines: list[str] = []
    for line in text.splitlines():
        words: list[str] = []
        for word in line.split(" "):
            if len(word) <= max_word_len:
                words.append(word)
            else:
                chunks = [word[i : i + max_word_len] for i in range(0, len(word), max_word_len)]
                words.append(" ".join(chunks))
        lines.append(" ".join(words))
    return "\n".join(lines)


def sanitize_for_funpay(text: str) -> str:
    """Clean, normalize, and clamp text to FunPay message rules."""
    cleaned = _strip_markdown(text or "").strip()
    if not cleaned:
        return ""

    # Collapse 3+ newlines into 2 and normalize trailing spaces per line
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Enforce max lines (FunPay limit is 20 lines)
    lines = cleaned.splitlines()
    if len(lines) > FUNPAY_MAX_LINES:
        kept = lines[: FUNPAY_MAX_LINES - 1]
        tail = " ".join(part.strip() for part in lines[FUNPAY_MAX_LINES - 1 :] if part.strip())
        if tail:
            kept.append(tail)
        cleaned = "\n".join(kept)

    cleaned = _wrap_long_words(cleaned, FUNPAY_MAX_WORD_LENGTH)

    # Enforce max length (FunPay limit is 2000 chars)
    if len(cleaned) > FUNPAY_MAX_LENGTH:
        cutoff = cleaned[: FUNPAY_MAX_LENGTH - 3].rstrip()
        last_space = cutoff.rfind(" ")
        if last_space > FUNPAY_MAX_LENGTH // 2:
            cutoff = cutoff[:last_space].rstrip()
        cleaned = f"{cutoff}..."

    return cleaned.strip()
