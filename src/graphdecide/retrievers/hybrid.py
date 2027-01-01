"""Hybrid retrieval: fuse passage rankings, then prepend graph facts.

Reciprocal rank fusion is used rather than score averaging because BM25 scores,
cosine similarities and graph path scores are on different scales and cannot be
compared directly.
"""

from __future__ import annotations

import time

from graphdecide.config import RetrievalConfig
from graphdecide.retrievers.base import Retriever, pack_context, reciprocal_rank_fusion
from graphdecide.retrievers.graph import GraphRetriever
from graphdecide.schema import Chunk, RetrievalResult


class HybridRetriever(Retriever):
    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        graph: GraphRetriever,
        rrf_k: int = 60,
        fact_budget_ratio: float = 0.2,
    ):
        self.name = "hybrid"
        self.dense = dense
        self.lexical = lexical
        self.graph = graph
        self.rrf_k = rrf_k
        self.fact_budget_ratio = fact_budget_ratio
        self._chunks_by_id: dict[str, Chunk] = {}

    def index(self, chunks: list[Chunk]) -> float:
        # Sub-retrievers are indexed by the caller; this only maps ids to chunks.
        start = time.perf_counter()
        self._chunks_by_id = {c.id: c for c in chunks}
        return time.perf_counter() - start

    def rank(self, question: str, top_k: int) -> list[tuple[str, float]]:
        rankings = [
            [cid for cid, _ in self.dense.rank(question, top_k * 2)],
            [cid for cid, _ in self.lexical.rank(question, top_k * 2)],
            [cid for cid, _ in self.graph.rank(question, top_k * 2)],
        ]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k)[:top_k]

    def retrieve(self, question: str, cfg: RetrievalConfig) -> RetrievalResult:
        start = time.perf_counter()
        ordered, trace = self.graph.candidate_facts(question)
        max_facts = max(1, int(cfg.context_budget * self.fact_budget_ratio / 12))
        facts = [t for t, _ in ordered[:max_facts]]
        fused = self.rank(question, cfg.top_k)
        context, used, tokens = pack_context(
            [cid for cid, _ in fused],
            self._chunks_by_id,
            cfg.context_budget,
            facts=facts,
            fact_budget_ratio=self.fact_budget_ratio,
        )
        trace["fused_top"] = fused[:5]
        return RetrievalResult(
            chunk_ids=used,
            context=context,
            facts=facts,
            latency_ms=(time.perf_counter() - start) * 1000,
            context_tokens=tokens,
            trace=trace,
        )
