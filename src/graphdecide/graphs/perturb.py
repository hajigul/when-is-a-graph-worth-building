"""Controlled damage to a knowledge graph.

Three failure modes, each matching something that goes wrong in practice:
corrupted edges (the extractor linked the wrong pair), dropped edges (it missed
the sentence), and merged entities (entity resolution collapsed two things that
are not the same).
"""

from __future__ import annotations

import random

from graphdecide.config import GraphConfig
from graphdecide.schema import Triple


def perturb(
    triples: list[Triple], entity_types: dict[str, str], cfg: GraphConfig
) -> tuple[list[Triple], dict[str, str]]:
    """Return damaged triples and the entity-merge map that was applied."""
    rng = random.Random(cfg.seed + 31337)
    by_type: dict[str, list[str]] = {}
    for name, kind in entity_types.items():
        by_type.setdefault(kind, []).append(name)
    for names in by_type.values():
        names.sort()

    out: list[Triple] = []
    for t in triples:
        if cfg.drop_rate and rng.random() < cfg.drop_rate:
            continue
        if cfg.corrupt_rate and rng.random() < cfg.corrupt_rate:
            pool = by_type.get(entity_types.get(t.tail, ""), [])
            if len(pool) > 1:
                wrong = rng.choice([p for p in pool if p != t.tail])
                out.append(Triple(t.head, t.rel, wrong, t.chunk_id))
                continue
        out.append(t)

    merge_map: dict[str, str] = {}
    if cfg.merge_rate:
        for names in [v for _, v in sorted(by_type.items())]:
            if len(names) < 2:
                continue
            n_merge = int(len(names) * cfg.merge_rate)
            victims = rng.sample(names, k=min(n_merge, len(names) - 1))
            for victim in victims:
                target = rng.choice([n for n in names if n != victim and n not in merge_map])
                merge_map[victim] = target
        if merge_map:
            out = [
                Triple(
                    merge_map.get(t.head, t.head),
                    t.rel,
                    merge_map.get(t.tail, t.tail),
                    t.chunk_id,
                )
                for t in out
            ]

    deduped: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    for t in out:
        if t.key() not in seen:
            seen.add(t.key())
            deduped.append(t)
    return deduped, merge_map


def graph_quality(gold: list[Triple], got: list[Triple]) -> dict[str, float]:
    """Precision, recall and F1 of a graph against the world's gold facts."""
    g = {t.key() for t in gold}
    p = {t.key() for t in got}
    if not p:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n_edges": 0}
    tp = len(g & p)
    precision = tp / len(p)
    recall = tp / len(g) if g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n_edges": len(p),
    }
