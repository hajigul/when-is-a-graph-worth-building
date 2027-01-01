"""Turns gold facts into documents.

The `dispersion` control is the scientific heart of this module. At dispersion 0
the facts along one reasoning chain (a person, their team, that team's city) are
written into the same document, so a single passage answers a multi-hop question
and a graph buys nothing. At dispersion 1 those facts are scattered across the
corpus, so answering requires joining passages, which is where a graph should pay
off. Sweeping this parameter is how the benchmark isolates the effect of structure.
"""

from __future__ import annotations

import random

from graphdecide.config import WorldConfig
from graphdecide.corpus import templates as T
from graphdecide.corpus.world import World
from graphdecide.schema import Chunk, Triple


def _render_fact(fact: Triple, rng: random.Random) -> str:
    template = rng.choice(T.DOC_TEMPLATES[fact.rel])
    return template.format(h=fact.head, t=fact.tail)


def _story_clusters(world: World, rng: random.Random) -> list[list[Triple]]:
    """Group facts into 'stories' that follow reasoning chains."""
    by_key = {f.key(): f for f in world.facts}
    claimed: set[tuple[str, str, str]] = set()
    clusters: list[list[Triple]] = []

    def take(candidates: list[Triple]) -> list[Triple]:
        out = []
        for f in candidates:
            if f.key() not in claimed:
                claimed.add(f.key())
                out.append(f)
        return out

    facts_by_head: dict[str, list[Triple]] = {}
    for f in world.facts:
        facts_by_head.setdefault(f.head, []).append(f)

    # One story per person: the person, their team, that team's city and projects.
    for person in world.by_type.get("person", []):
        chain: list[Triple] = list(facts_by_head.get(person, []))
        team = world.one_tail(person, "member_of")
        if team:
            chain += [f for f in facts_by_head.get(team, []) if f.rel == "based_in"]
            chain += [f for f in facts_by_head.get(team, []) if f.rel == "owns"][:2]
        for project in world.tails(person, "works_on"):
            chain += facts_by_head.get(project, [])
        picked = take(chain)
        if picked:
            clusters.append(picked)

    # One story per incident: the incident, what it hit, and that project's stack.
    for incident in world.by_type.get("incident", []):
        chain = list(facts_by_head.get(incident, []))
        for project in world.tails(incident, "affected"):
            chain += facts_by_head.get(project, [])
        picked = take(chain)
        if picked:
            clusters.append(picked)

    # Anything still unclaimed, grouped by head entity.
    leftovers: dict[str, list[Triple]] = {}
    for key, fact in by_key.items():
        if key not in claimed:
            leftovers.setdefault(fact.head, []).append(fact)
    for group in leftovers.values():
        clusters.append(group)

    rng.shuffle(clusters)
    return clusters


def _filler_sentence(world: World, rng: random.Random) -> str:
    """A sentence that names a real entity but states no target relation."""
    pool = (
        world.by_type.get("project", [])
        + world.by_type.get("team", [])
        + world.by_type.get("person", [])
    )
    return rng.choice(T.FILLER_TEMPLATES).format(a=rng.choice(pool))


def build_documents(world: World, cfg: WorldConfig) -> list[Chunk]:
    """Render every gold fact into exactly one chunk, then pad with filler."""
    rng = random.Random(cfg.seed + 7919)
    clusters = _story_clusters(world, rng)

    # Split facts into those that stay with their story and those that scatter.
    grouped: list[list[Triple]] = []
    scattered: list[Triple] = []
    for cluster in clusters:
        keep: list[Triple] = []
        for fact in cluster:
            if rng.random() < cfg.dispersion:
                scattered.append(fact)
            else:
                keep.append(fact)
        if keep:
            grouped.append(keep)

    max_facts = max(1, cfg.doc_sentences - 2)  # leave room for filler
    bundles: list[list[Triple]] = []
    for cluster in grouped:
        for i in range(0, len(cluster), max_facts):
            bundles.append(cluster[i : i + max_facts])

    # Scattered facts go into small documents of their own, so that joining them
    # requires retrieving several passages.
    rng.shuffle(scattered)
    per_doc = max(1, max_facts // 2)
    for i in range(0, len(scattered), per_doc):
        bundles.append(scattered[i : i + per_doc])

    rng.shuffle(bundles)

    chunks: list[Chunk] = []
    for i, bundle in enumerate(bundles):
        sentences = [(_render_fact(f, rng), f) for f in bundle]
        n_filler = max(0, cfg.doc_sentences - len(sentences))
        filler = [(_filler_sentence(world, rng), None) for _ in range(n_filler)]
        body = sentences + filler
        rng.shuffle(body)
        chunk_id = f"c{i:05d}"
        chunks.append(
            Chunk(
                id=chunk_id,
                title=f"{rng.choice(T.DOC_TITLES)} {i + 1}",
                text=" ".join(s for s, _ in body),
                doc_id=chunk_id,
                fact_keys=[f.key() for _, f in body if f is not None],
            )
        )

    # Pad the corpus with filler-only documents so that corpus size can be varied
    # independently of how many facts the world contains.
    while len(chunks) < cfg.corpus_size:
        i = len(chunks)
        chunk_id = f"c{i:05d}"
        body = [_filler_sentence(world, rng) for _ in range(cfg.doc_sentences)]
        chunks.append(
            Chunk(
                id=chunk_id,
                title=f"{rng.choice(T.DOC_TITLES)} {i + 1}",
                text=" ".join(body),
                doc_id=chunk_id,
                fact_keys=[],
            )
        )
    return chunks


def attach_provenance(facts: list[Triple], chunks: list[Chunk]) -> list[Triple]:
    """Return facts stamped with the chunk that states them."""
    where: dict[tuple[str, str, str], str] = {}
    for chunk in chunks:
        for key in chunk.fact_keys:
            where.setdefault(tuple(key), chunk.id)
    return [
        Triple(f.head, f.rel, f.tail, where.get(f.key()))
        for f in facts
        if f.key() in where
    ]
