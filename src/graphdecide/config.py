"""Configuration objects. YAML files in configs/ map directly onto these."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class WorldConfig:
    """Controls the size and difficulty of a generated world."""

    seed: int = 0
    n_people: int = 60
    n_teams: int = 10
    n_projects: int = 24
    n_technologies: int = 14
    n_customers: int = 12
    n_incidents: int = 10
    n_cities: int = 6
    # Target number of retrievable chunks. Filler documents pad to this size.
    corpus_size: int = 400
    # Probability that the facts behind one multi-hop question land in different documents.
    dispersion: float = 0.9
    # How many near-miss entity names to add (lexical distractors).
    distractor_rate: float = 0.25
    # Sentences per document.
    doc_sentences: int = 6


@dataclass
class GraphConfig:
    """How the knowledge graph is obtained and how badly it is damaged."""

    # oracle | extracted
    source: str = "oracle"
    corrupt_rate: float = 0.0  # fraction of edges whose tail is swapped
    drop_rate: float = 0.0  # fraction of edges deleted
    merge_rate: float = 0.0  # fraction of entities wrongly merged (entity-resolution error)
    seed: int = 0


@dataclass
class RetrievalConfig:
    # Equal context budget for every system, in tokens.
    context_budget: int = 1200
    top_k: int = 20
    max_hops: int = 2
    # lsa | minilm | bge-small  (lsa needs no model download)
    encoder: str = "lsa"
    lsa_dim: int = 192
    rrf_k: int = 60
    # Share of the graph system's budget spent on verbalized facts vs source chunks.
    fact_budget_ratio: float = 0.35


@dataclass
class CostConfig:
    """Rough cost model, in US dollars. Defaults are order-of-magnitude figures
    for a small hosted model; override them for your own deployment."""

    usd_per_1k_context_tokens: float = 0.00015
    usd_per_1k_extraction_tokens: float = 0.00015
    # Extra tokens spent per chunk when an LLM builds the graph.
    extraction_tokens_per_chunk: int = 420
    # Monthly query volume used for the payback estimate in the advisor.
    monthly_queries: int = 100_000


@dataclass
class RunConfig:
    name: str = "default"
    world: WorldConfig = field(default_factory=WorldConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    reader: str = "extractive"  # extractive | ollama | none
    ollama_model: str = "llama3.2:3b"
    systems: list[str] = field(default_factory=lambda: ["bm25", "vector", "graph", "hybrid"])

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunConfig:
        sub = {
            "world": WorldConfig,
            "graph": GraphConfig,
            "retrieval": RetrievalConfig,
            "cost": CostConfig,
        }
        kwargs: dict[str, Any] = {}
        known = {f.name for f in fields(cls)}
        for key, value in raw.items():
            if key in sub and isinstance(value, dict):
                kwargs[key] = sub[key](**value)
            elif key in known:
                kwargs[key] = value
        return cls(**kwargs)
