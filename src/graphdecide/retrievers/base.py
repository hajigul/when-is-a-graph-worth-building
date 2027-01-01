"""Retriever interface and the context packer.

Every system is handed the same token budget. Without that, a comparison between
vector RAG and GraphRAG mostly measures who was allowed to stuff more text into
the prompt, which is the flaw that makes many published GraphRAG wins hard to read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from graphdecide.config import RetrievalConfig
from graphdecide.schema import Chunk, RetrievalResult, Triple
from graphdecide.textutil import approx_tokens, truncate_to_tokens, word_count


def approx_tokens_from_words(words: int) -> int:
    return int(round(words * 1.3))


@dataclass
class Retriever:
    """Base class. Subclasses implement `rank` and may override `retrieve`."""

    name: str = "base"

    def index(self, chunks: list[Chunk]) -> float:
        """Build any index. Returns build time in seconds."""
        return 0.0

    def rank(self, question: str, top_k: int) -> list[tuple[str, float]]:
        raise NotImplementedError

    def retrieve(self, question: str, cfg: RetrievalConfig) -> RetrievalResult:
        start = time.perf_counter()
        ranked = self.rank(question, cfg.top_k)
        chunk_ids = [cid for cid, _ in ranked]
        context, used, tokens = pack_context(
            chunk_ids, self._chunk_map(), cfg.context_budget, facts=None
        )
        return RetrievalResult(
            chunk_ids=used,
            context=context,
            latency_ms=(time.perf_counter() - start) * 1000,
            context_tokens=tokens,
            trace={"ranked": ranked[: cfg.top_k]},
        )

    def _chunk_map(self) -> dict[str, Chunk]:
        return getattr(self, "_chunks_by_id", {})


FACT_SEP = " | "


def verbalize_facts(facts: list[Triple]) -> str:
    """Render facts as a small table.

    The pipe separator keeps entity names with spaces unambiguous, so the same
    block can be read by a language model and parsed back exactly for scoring.
    """
    lines = [f"- {f.head}{FACT_SEP}{f.rel}{FACT_SEP}{f.tail}" for f in facts]
    return "Known facts (head | relation | tail):\n" + "\n".join(lines) if lines else ""


def parse_facts(context: str) -> list[Triple]:
    """Recover the facts block written by `verbalize_facts`."""
    out: list[Triple] = []
    for line in context.splitlines():
        line = line.strip()
        if not line.startswith("- ") or FACT_SEP not in line:
            continue
        parts = [p.strip() for p in line[2:].split(FACT_SEP)]
        if len(parts) == 3 and all(parts):
            out.append(Triple(parts[0], parts[1], parts[2]))
    return out


def pack_context(
    chunk_ids: list[str],
    chunks_by_id: dict[str, Chunk],
    budget: int,
    facts: list[Triple] | None = None,
    fact_budget_ratio: float = 0.0,
) -> tuple[str, list[str], int]:
    """Fill the budget with facts first (if any), then passages in rank order.

    Returns the context string, the chunk ids that actually fit, and the token count.
    """
    # Budget is tracked in words and converted once at the end. Summing rounded
    # per-piece token counts drifts above the budget by a token or two, which
    # would quietly give some systems more context than others.
    parts: list[str] = []
    used_words = 0

    def fits(extra_words: int) -> bool:
        return approx_tokens_from_words(used_words + extra_words) <= budget

    if facts:
        fact_budget = int(budget * fact_budget_ratio)
        text = verbalize_facts(facts)
        if approx_tokens(text) > fact_budget:
            text = truncate_to_tokens(text, fact_budget)
        if text:
            parts.append(text)
            used_words += word_count(text)

    used_ids: list[str] = []
    if chunk_ids:
        parts.append("Passages:")
        used_words += 1
    for cid in chunk_ids:
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            continue
        piece = f"[{cid}] {chunk.full_text()}"
        if not fits(word_count(piece)):
            continue
        parts.append(piece)
        used_ids.append(cid)
        used_words += word_count(piece)
    context = "\n".join(parts)
    return context, used_ids, approx_tokens(context)


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Standard RRF: score an item by 1/(k + rank) summed over rankings."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=False):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])
