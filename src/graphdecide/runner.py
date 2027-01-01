"""Runs one condition, or a whole grid of them.

A *condition* is one world (size, dispersion, seed) paired with one graph variant
(how the graph was built and how damaged it is). Within a condition every system
sees the same questions and the same token budget, so differences come only from
how each one finds evidence.
"""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any

from graphdecide import metrics as M
from graphdecide.config import CostConfig, GraphConfig, RetrievalConfig, WorldConfig
from graphdecide.corpus import generate_corpus
from graphdecide.graphs.build import alias_index_for, build_graph
from graphdecide.graphs.extract import EntityMatcher
from graphdecide.paths import conditions_path, rows_path
from graphdecide.retrievers.bm25 import BM25Retriever
from graphdecide.retrievers.dense import DenseRetriever
from graphdecide.retrievers.graph import GraphRetriever
from graphdecide.retrievers.hybrid import HybridRetriever
from graphdecide.schema import Corpus

SYSTEMS = ("bm25", "vector", "graph", "hybrid")
# Systems that need a knowledge graph, and therefore pay to build one.
GRAPH_SYSTEMS = ("graph", "hybrid")


@dataclass
class GridSpec:
    name: str = "main"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    dispersion: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    corpus_size: list[int] = field(default_factory=lambda: [200, 800])
    # Traversal depth for the graph systems. A graph can only answer a k-hop
    # question if it is allowed to walk k hops, so depth is swept as a factor.
    max_hops: list[int] = field(default_factory=lambda: [2, 3])
    graph_variants: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"source": "oracle"},
            {"source": "extracted"},
            {"source": "extracted", "corrupt_rate": 0.15},
            {"source": "extracted", "corrupt_rate": 0.30},
            {"source": "extracted", "drop_rate": 0.30},
            {"source": "extracted", "merge_rate": 0.10},
        ]
    )
    retrieval: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)
    world: dict[str, Any] = field(default_factory=dict)
    per_type: int = 12
    systems: list[str] = field(default_factory=lambda: list(SYSTEMS))
    reader: str = "none"
    ollama_model: str = "llama3.2:3b"

    @classmethod
    def from_yaml(cls, path: str | Path) -> GridSpec:
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def n_conditions(self) -> int:
        return (
            len(self.seeds)
            * len(self.dispersion)
            * len(self.corpus_size)
            * len(self.graph_variants)
            * len(self.max_hops)
        )


def build_systems(
    corpus: Corpus, store, retrieval: RetrievalConfig, wanted: list[str]
) -> tuple[dict[str, Any], dict[str, float]]:
    """Construct the requested retrievers and report index build times."""
    build_s: dict[str, float] = {}
    dense = DenseRetriever(retrieval.encoder, retrieval.lsa_dim)
    lexical = BM25Retriever()
    graph = GraphRetriever(store, retrieval.max_hops)

    made: dict[str, Any] = {}
    if "vector" in wanted or "hybrid" in wanted:
        build_s["vector"] = dense.index(corpus.chunks)
    if "bm25" in wanted or "hybrid" in wanted:
        build_s["bm25"] = lexical.index(corpus.chunks)
    if "graph" in wanted or "hybrid" in wanted:
        build_s["graph"] = graph.index(corpus.chunks)

    if "bm25" in wanted:
        made["bm25"] = lexical
    if "vector" in wanted:
        made["vector"] = dense
    if "graph" in wanted:
        made["graph"] = graph
    if "hybrid" in wanted:
        hybrid = HybridRetriever(
            dense, lexical, graph, retrieval.rrf_k, retrieval.fact_budget_ratio * 0.6
        )
        build_s["hybrid"] = hybrid.index(corpus.chunks)
        made["hybrid"] = hybrid
    return made, build_s


def run_condition(
    world: WorldConfig,
    graph_cfg: GraphConfig,
    retrieval: RetrievalConfig,
    cost: CostConfig,
    systems: list[str],
    per_type: int = 12,
    reader: str = "none",
    ollama_model: str = "llama3.2:3b",
    condition_id: str = "c0",
    variant_tag: str = "",
    pooled_condition: str = "",
) -> tuple[list[dict], dict]:
    corpus = generate_corpus(world, name=condition_id, per_type=per_type)
    store, quality = build_graph(corpus, graph_cfg)
    matcher = EntityMatcher(alias_index_for(corpus))
    chunks_by_id = corpus.chunk_by_id()

    retrievers, build_s = build_systems(corpus, store, retrieval, systems)

    reader_fn: Callable | None = None
    if reader == "ollama":
        from graphdecide.readers.ollama import OllamaReader

        llm = OllamaReader(ollama_model)
        if llm.available():
            reader_fn = llm.answer

    graph_build_usd = M.build_cost_usd(
        len(corpus.chunks), cost.extraction_tokens_per_chunk, cost.usd_per_1k_extraction_tokens
    )

    rows: list[dict] = []
    for name, retriever in retrievers.items():
        # For the graph systems, measure what traversal could see as well as what
        # survived ranking: the gap between the two is a ranking problem, not a
        # reachability one, and the two call for completely different fixes.
        source = (
            retriever.graph if isinstance(retriever, HybridRetriever)
            else retriever if isinstance(retriever, GraphRetriever)
            else None
        )
        for question in corpus.questions:
            result = retriever.retrieve(question.text, retrieval)
            recovered = M.recover_facts(result, chunks_by_id, matcher, corpus.entities)
            row = {
                "condition": condition_id,
                "variant": variant_tag or graph_cfg.source,
                # The same condition under a different world seed. Seeds are
                # replicates, so labels are pooled across them for statistical power.
                "pooled_condition": pooled_condition or condition_id,
                "system": name,
                "question_id": question.id,
                "qtype": question.qtype,
                "hops": question.hops,
                "answer_kind": question.answer_kind,
                "n_gold_chunks": len(question.gold_chunks),
                "seed": world.seed,
                "dispersion": world.dispersion,
                "corpus_size": len(corpus.chunks),
                "max_hops": retrieval.max_hops,
                "graph_source": graph_cfg.source,
                "corrupt_rate": graph_cfg.corrupt_rate,
                "drop_rate": graph_cfg.drop_rate,
                "merge_rate": graph_cfg.merge_rate,
                "graph_precision": quality["precision"],
                "graph_recall": quality["recall"],
                "context_tokens": result.context_tokens,
                "latency_ms": round(result.latency_ms, 3),
                "query_usd": M.cost_usd(result.context_tokens, cost.usd_per_1k_context_tokens),
                "build_s": round(build_s.get(name, 0.0), 4),
                "graph_build_usd": graph_build_usd if name in GRAPH_SYSTEMS else 0.0,
            }
            row.update(M.chunk_metrics(question, result))
            row.update(M.answer_metrics(question, recovered))
            if source is not None and question.gold_triples:
                # A strict funnel: facts the traversal could see, then the subset
                # that survived ranking into the prompt's fact block. Both are
                # measured on the same population, so the drop between them is
                # attributable to ranking alone.
                gold = {t.key() for t in question.gold_triples}
                reachable = {t.key() for t, _ in source.candidate_facts(question.text)[0]}
                in_prompt = {t.key() for t in result.facts}
                row["graph_fact_reach"] = len(gold & reachable) / len(gold)
                row["graph_fact_kept"] = len(gold & in_prompt) / len(gold)
            if reader_fn is not None:
                prediction = reader_fn(question, result.context)
                scored = M.score_prediction(question, prediction)
                row["llm_em"] = scored["em"]
                row["llm_f1"] = scored["f1"]
                row["prediction"] = prediction[:200]
            rows.append(row)

    meta = {
        "condition": condition_id,
        "world": asdict(world),
        "graph": asdict(graph_cfg),
        "graph_quality": quality,
        "n_questions": len(corpus.questions),
        "n_chunks": len(corpus.chunks),
        "build_s": build_s,
        "encoder": retrieval.encoder,
        "context_budget": retrieval.context_budget,
    }
    return rows, meta


def run_grid(
    spec: GridSpec,
    out_dir: str | Path = "results",
    progress: Callable[[str], None] | None = print,
) -> tuple[list[dict], list[dict]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retrieval = RetrievalConfig(**spec.retrieval)
    cost = CostConfig(**spec.cost)

    all_rows: list[dict] = []
    all_meta: list[dict] = []
    combos = list(
        product(
            spec.seeds, spec.dispersion, spec.corpus_size, spec.graph_variants, spec.max_hops
        )
    )
    started = time.perf_counter()

    for i, (seed, dispersion, size, variant, hops) in enumerate(combos):
        world = WorldConfig(seed=seed, dispersion=dispersion, corpus_size=size, **spec.world)
        graph_cfg = GraphConfig(seed=seed, **variant)
        retrieval_here = replace(retrieval, max_hops=hops)
        tag = _variant_tag(variant)
        pooled = f"d{dispersion}_n{size}_{tag}_h{hops}"
        cid = f"s{seed}_{pooled}"
        rows, meta = run_condition(
            world, graph_cfg, retrieval_here, cost, spec.systems, spec.per_type,
            spec.reader, spec.ollama_model, cid, tag, pooled,
        )
        all_rows += rows
        all_meta.append(meta)
        if progress:
            done = i + 1
            elapsed = time.perf_counter() - started
            eta = elapsed / done * (len(combos) - done)
            progress(
                f"[{done}/{len(combos)}] {cid}  graphP={meta['graph_quality']['precision']:.2f}"
                f"  {elapsed:.0f}s elapsed, ~{eta:.0f}s left"
            )

    rows_file = rows_path(out_dir, spec.name, for_writing=True)
    with gzip.open(rows_file, "wt") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")
    conditions_path(out_dir, spec.name).write_text(json.dumps(all_meta, indent=1))
    if progress:
        progress(f"wrote {len(all_rows)} rows to {rows_file}")
    return all_rows, all_meta


def _variant_tag(variant: dict[str, Any]) -> str:
    bits = [str(variant.get("source", "oracle"))]
    for key, short in (("corrupt_rate", "cor"), ("drop_rate", "drop"), ("merge_rate", "mrg")):
        if variant.get(key):
            bits.append(f"{short}{int(variant[key] * 100)}")
    return "-".join(bits)
