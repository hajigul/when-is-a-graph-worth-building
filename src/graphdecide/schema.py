"""Core data structures shared by the generator, retrievers and evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Answer kinds decide how a prediction is scored (see metrics.py).
ANSWER_KINDS = ("span", "set", "count", "bool")

QUESTION_TYPES = (
    "single_hop",
    "two_hop",
    "three_hop",
    "set_list",
    "aggregation_count",
    "comparison",
    "negation",
)

# Question types whose evidence is spread over many chunks by construction.
MULTI_EVIDENCE_TYPES = ("two_hop", "three_hop", "set_list", "aggregation_count", "comparison")


@dataclass(frozen=True)
class Triple:
    """A single fact, optionally with the chunk it was stated in."""

    head: str
    rel: str
    tail: str
    chunk_id: str | None = None

    def key(self) -> tuple[str, str, str]:
        """Identity of the fact, ignoring where it came from."""
        return (self.head, self.rel, self.tail)

    def verbalize(self) -> str:
        return f"{self.head} --[{self.rel}]--> {self.tail}"


@dataclass
class Chunk:
    """A retrievable passage. One chunk is one short document."""

    id: str
    title: str
    text: str
    doc_id: str
    # Facts actually stated in this chunk, for scoring and provenance.
    fact_keys: list[tuple[str, str, str]] = field(default_factory=list)

    def full_text(self) -> str:
        return f"{self.title}. {self.text}"


@dataclass
class Question:
    id: str
    qtype: str
    text: str
    answers: list[str]
    answer_kind: str
    gold_chunks: list[str]
    gold_triples: list[Triple]
    hops: int
    # Entities the question names, used by the graph retriever's linker and for analysis.
    seed_entities: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.answer_kind not in ANSWER_KINDS:
            raise ValueError(f"unknown answer_kind {self.answer_kind!r}")
        if self.qtype not in QUESTION_TYPES:
            raise ValueError(f"unknown qtype {self.qtype!r}")


@dataclass
class Corpus:
    """A generated world: passages, gold facts and questions."""

    name: str
    chunks: list[Chunk]
    questions: list[Question]
    triples: list[Triple]
    entities: dict[str, str]  # canonical name -> type
    meta: dict[str, Any] = field(default_factory=dict)

    def chunk_by_id(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    # ------------------------------------------------------------------ io
    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "meta": self.meta,
            "entities": self.entities,
            "chunks": [asdict(c) for c in self.chunks],
            "triples": [asdict(t) for t in self.triples],
            "questions": [
                {**asdict(q), "gold_triples": [asdict(t) for t in q.gold_triples]}
                for q in self.questions
            ],
        }
        path.write_text(json.dumps(payload, indent=1))

    @classmethod
    def from_json(cls, path: str | Path) -> Corpus:
        raw = json.loads(Path(path).read_text())
        chunks = [
            Chunk(
                id=c["id"],
                title=c["title"],
                text=c["text"],
                doc_id=c["doc_id"],
                fact_keys=[tuple(k) for k in c.get("fact_keys", [])],
            )
            for c in raw["chunks"]
        ]
        triples = [Triple(**t) for t in raw["triples"]]
        questions = [
            Question(
                id=q["id"],
                qtype=q["qtype"],
                text=q["text"],
                answers=q["answers"],
                answer_kind=q["answer_kind"],
                gold_chunks=q["gold_chunks"],
                gold_triples=[Triple(**t) for t in q["gold_triples"]],
                hops=q["hops"],
                seed_entities=q.get("seed_entities", []),
            )
            for q in raw["questions"]
        ]
        return cls(
            name=raw["name"],
            chunks=chunks,
            questions=questions,
            triples=triples,
            entities=raw["entities"],
            meta=raw.get("meta", {}),
        )


@dataclass
class RetrievalResult:
    """What a retriever returns. Every system is capped at the same token budget."""

    chunk_ids: list[str]
    context: str
    facts: list[Triple] = field(default_factory=list)
    latency_ms: float = 0.0
    context_tokens: int = 0
    # Free-form detail for the UI (entity links, hops taken, fusion ranks).
    trace: dict[str, Any] = field(default_factory=dict)
