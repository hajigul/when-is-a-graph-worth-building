"""Ties the world, documents and questions into one reproducible Corpus."""

from __future__ import annotations

from graphdecide.config import WorldConfig
from graphdecide.corpus.questions import generate_questions
from graphdecide.corpus.render import attach_provenance, build_documents
from graphdecide.corpus.world import build_world
from graphdecide.schema import Corpus


def generate_corpus(cfg: WorldConfig, name: str = "world", per_type: int = 12) -> Corpus:
    world = build_world(cfg)
    chunks = build_documents(world, cfg)
    facts = attach_provenance(world.facts, chunks)
    questions = generate_questions(world, facts, cfg.seed, per_type=per_type)
    return Corpus(
        name=name,
        chunks=chunks,
        questions=questions,
        triples=facts,
        entities=dict(world.entities),
        meta={
            "seed": cfg.seed,
            "corpus_size": len(chunks),
            "dispersion": cfg.dispersion,
            "n_facts": len(facts),
            "n_questions": len(questions),
            "distractors": sorted(world.distractors),
            "world": cfg.__dict__.copy(),
        },
    )
