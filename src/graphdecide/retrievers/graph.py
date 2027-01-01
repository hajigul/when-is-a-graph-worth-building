"""GraphRAG retrieval: link, traverse, rank facts, then fetch their passages.

Two retrieval modes run together, mirroring what production GraphRAG systems do:

* local search - expand outward from the entities named in the question and keep
  the edges that match what the question is asking for.
* relation-complete search - when a question is about a whole relation rather than
  a named entity ("how many projects use Kafka", "which teams are not in Lisbon"),
  pull every edge of that relation, capped so it cannot swamp the budget. This is
  the aggregation case that top-k passage retrieval structurally cannot serve.
"""

from __future__ import annotations

import time

from graphdecide.config import RetrievalConfig
from graphdecide.graphs.store import GraphStore
from graphdecide.retrievers.base import Retriever, pack_context
from graphdecide.schema import Chunk, RetrievalResult, Triple

# A relation is pulled in whole only if the question points at it clearly and the
# relation is small enough that the facts still fit a prompt.
RELATION_SCORE_FLOOR = 0.3
RELATION_MAX_EDGES = 60


class GraphRetriever(Retriever):
    def __init__(self, store: GraphStore, max_hops: int = 2):
        self.name = "graph"
        self.store = store
        self.max_hops = max_hops
        self._chunks_by_id: dict[str, Chunk] = {}

    def index(self, chunks: list[Chunk]) -> float:
        start = time.perf_counter()
        self._chunks_by_id = {c.id: c for c in chunks}
        return time.perf_counter() - start

    # ------------------------------------------------------------ scoring
    def candidate_facts(self, question: str) -> tuple[list[tuple[Triple, float]], dict]:
        """Every fact the traversal can see, ranked but not yet cut to the budget.

        Exposed so evaluation can separate two different failures: facts the graph
        never reached, and facts it reached but ranked out of the prompt.
        """
        seeds = self.store.link_entities(question)
        rel_scores = self.store.score_relations(question)
        scored: dict[tuple[str, str, str], tuple[Triple, float]] = {}

        for triple, hop in self.store.expand(seeds, self.max_hops):
            score = 2.0 * rel_scores.get(triple.rel, 0.0) + 1.0 / (1 + hop)
            if triple.head in seeds or triple.tail in seeds:
                score += 0.5
            scored[triple.key()] = (triple, score)

        wanted = [
            rel
            for rel, score in rel_scores.items()
            if score >= RELATION_SCORE_FLOOR
            and 0 < self.store.relation_edge_count(rel) <= RELATION_MAX_EDGES
        ]
        for rel in wanted:
            for triple in self.store.edges_by_relation(rel):
                if triple.key() in scored:
                    continue
                score = 2.0 * rel_scores[rel] + 0.25
                scored[triple.key()] = (triple, score)

        ordered = sorted(scored.values(), key=lambda ts: -ts[1])
        trace = {
            "seeds": seeds,
            "relations": {r: round(s, 3) for r, s in rel_scores.items() if s > 0},
            "relation_complete": wanted,
            "candidates": len(ordered),
        }
        return ordered, trace

    def rank(self, question: str, top_k: int) -> list[tuple[str, float]]:
        ordered, _ = self.candidate_facts(question)
        chunk_scores: dict[str, float] = {}
        for triple, score in ordered:
            if triple.chunk_id:
                chunk_scores[triple.chunk_id] = max(chunk_scores.get(triple.chunk_id, 0.0), score)
        return sorted(chunk_scores.items(), key=lambda kv: -kv[1])[:top_k]

    def retrieve(self, question: str, cfg: RetrievalConfig) -> RetrievalResult:
        start = time.perf_counter()
        ordered, trace = self.candidate_facts(question)

        # Facts first, capped by the share of the budget reserved for them.
        max_facts = max(1, int(cfg.context_budget * cfg.fact_budget_ratio / 12))
        facts = [t for t, _ in ordered[:max_facts]]

        chunk_ids: list[str] = []
        for triple, _ in ordered:
            if triple.chunk_id and triple.chunk_id not in chunk_ids:
                chunk_ids.append(triple.chunk_id)
            if len(chunk_ids) >= cfg.top_k:
                break

        context, used, tokens = pack_context(
            chunk_ids,
            self._chunks_by_id,
            cfg.context_budget,
            facts=facts,
            fact_budget_ratio=cfg.fact_budget_ratio,
        )
        trace["n_facts"] = len(facts)
        return RetrievalResult(
            chunk_ids=used,
            context=context,
            facts=facts,
            latency_ms=(time.perf_counter() - start) * 1000,
            context_tokens=tokens,
            trace=trace,
        )
