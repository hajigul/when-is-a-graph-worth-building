"""Shared state for the web app: cached corpora, graphs and retrievers.

Building a world and its indexes takes a couple of seconds, so each variant is
built once on first use and then kept. The playground lets a visitor switch
between variants to see the effect of evidence dispersion and graph damage
without waiting for a full sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from graphdecide.config import GraphConfig, RetrievalConfig, WorldConfig
from graphdecide.corpus import generate_corpus
from graphdecide.graphs.build import alias_index_for, build_graph
from graphdecide.graphs.extract import EntityMatcher
from graphdecide.metrics import answer_metrics, chunk_metrics, recover_facts
from graphdecide.runner import build_systems
from graphdecide.schema import Corpus

# Named presets, so the UI offers meaningful choices rather than raw numbers.
DISPERSION_PRESETS = {
    "colocated": 0.0,
    "mixed": 0.5,
    "scattered": 1.0,
}
GRAPH_PRESETS = {
    "perfect": {"source": "oracle"},
    "extracted": {"source": "extracted"},
    "damaged": {"source": "extracted", "corrupt_rate": 0.30},
    "incomplete": {"source": "extracted", "drop_rate": 0.30},
}


@dataclass
class Scenario:
    corpus: Corpus
    retrievers: dict[str, Any]
    matcher: EntityMatcher
    quality: dict[str, Any]
    graph_stats: dict[str, int]


@lru_cache(maxsize=12)
def get_scenario(
    dispersion_key: str = "scattered",
    graph_key: str = "extracted",
    corpus_size: int = 400,
    max_hops: int = 2,
    seed: int = 0,
) -> Scenario:
    world = WorldConfig(
        seed=seed,
        corpus_size=corpus_size,
        dispersion=DISPERSION_PRESETS.get(dispersion_key, 1.0),
    )
    corpus = generate_corpus(world, name=f"{dispersion_key}-{graph_key}", per_type=12)
    graph_cfg = GraphConfig(seed=seed, **GRAPH_PRESETS.get(graph_key, {"source": "extracted"}))
    store, quality = build_graph(corpus, graph_cfg)
    retrieval = RetrievalConfig(max_hops=max_hops)
    retrievers, _ = build_systems(
        corpus, store, retrieval, ["bm25", "vector", "graph", "hybrid"]
    )
    return Scenario(
        corpus=corpus,
        retrievers=retrievers,
        matcher=EntityMatcher(alias_index_for(corpus)),
        quality=quality,
        graph_stats=store.stats(),
    )


def run_playground(
    question_text: str,
    scenario: Scenario,
    gold_question=None,
    max_hops: int = 2,
) -> dict[str, Any]:
    """Run every system on one question and return everything needed to show it."""
    retrieval = RetrievalConfig(max_hops=max_hops)
    chunks_by_id = scenario.corpus.chunk_by_id()
    gold_chunks = set(gold_question.gold_chunks) if gold_question else set()
    out: dict[str, Any] = {"systems": [], "gold_chunks": sorted(gold_chunks)}

    for name, retriever in scenario.retrievers.items():
        result = retriever.retrieve(question_text, retrieval)
        recovered = recover_facts(
            result, chunks_by_id, scenario.matcher, scenario.corpus.entities
        )
        passages = []
        for cid in result.chunk_ids[:12]:
            chunk = chunks_by_id.get(cid)
            if chunk is None:
                continue
            passages.append(
                {
                    "id": cid,
                    "title": chunk.title,
                    "text": chunk.full_text(),
                    "is_gold": cid in gold_chunks,
                }
            )
        entry: dict[str, Any] = {
            "system": name,
            "passages": passages,
            "n_passages": len(result.chunk_ids),
            "facts": [
                {"head": f.head, "rel": f.rel, "tail": f.tail} for f in result.facts[:25]
            ],
            "context_tokens": result.context_tokens,
            "latency_ms": round(result.latency_ms, 2),
            "trace": {k: v for k, v in result.trace.items() if k != "ranked"},
        }
        if gold_question is not None:
            entry.update(chunk_metrics(gold_question, result))
            entry.update(answer_metrics(gold_question, recovered))
            entry["missing_facts"] = [
                t.verbalize()
                for t in gold_question.gold_triples
                if t.key() not in recovered
            ]
        out["systems"].append(entry)
    return out
