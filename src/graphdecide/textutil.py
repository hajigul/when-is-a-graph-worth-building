"""Small text helpers shared across retrieval, reading and scoring."""

from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")
_ARTICLES = {"a", "an", "the"}


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and articles. Used for answer matching."""
    text = _PUNCT.sub(" ", text.lower())
    tokens = [t for t in _WS.split(text) if t and t not in _ARTICLES]
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return [t for t in _WS.split(_PUNCT.sub(" ", text.lower())) if t]


def word_count(text: str) -> int:
    return len(_WS.split(text.strip())) if text.strip() else 0


def approx_tokens(text: str) -> int:
    """Approximate LLM token count without a tokenizer dependency.

    Word count times 1.3 is within a few percent of GPT-style tokenizers for
    ordinary English prose, and it is deterministic across machines.
    """
    return int(round(word_count(text) * 1.3))


def truncate_to_tokens(text: str, budget: int) -> str:
    """Cut text so that approx_tokens(result) <= budget, on a word boundary."""
    if budget <= 0:
        return ""
    words = _WS.split(text.strip())
    keep = max(0, int(budget / 1.3))
    if len(words) <= keep:
        return text.strip()
    return " ".join(words[:keep])
