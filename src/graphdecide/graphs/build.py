"""Produces the graph a run will use, in whatever condition the config asks for."""

from __future__ import annotations

from graphdecide.config import GraphConfig
from graphdecide.graphs.extract import extract_graph
from graphdecide.graphs.perturb import graph_quality, perturb
from graphdecide.graphs.store import GraphStore
from graphdecide.schema import Corpus, Triple


def alias_index_for(corpus: Corpus) -> dict[str, str]:
    index = {name.lower(): name for name in corpus.entities}
    for name, kind in corpus.entities.items():
        if kind == "project" and name.lower().startswith("project "):
            index.setdefault(name[len("Project ") :].lower(), name)
    return index


def build_graph(corpus: Corpus, cfg: GraphConfig) -> tuple[GraphStore, dict[str, float]]:
    """Build the graph and report how good it turned out to be."""
    aliases = alias_index_for(corpus)
    if cfg.source == "oracle":
        base: list[Triple] = list(corpus.triples)
    elif cfg.source == "extracted":
        base = extract_graph(corpus.chunks, aliases, corpus.entities)
    else:
        raise ValueError(f"unknown graph source {cfg.source!r}")

    damaged, merge_map = perturb(base, corpus.entities, cfg)
    quality = graph_quality(corpus.triples, damaged)
    quality["source"] = cfg.source
    quality["merged_entities"] = len(merge_map)
    store = GraphStore.from_triples(damaged, corpus.entities, aliases)
    return store, quality
