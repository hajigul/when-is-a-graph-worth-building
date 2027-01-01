"""Run the comparison on a visitor's own passages and questions.

The benchmark's own worlds come with gold facts. Uploaded data does not, so two
things change. Entities are found with a proper-noun detector instead of a known
list, and the graph is built from entity co-occurrence within a sentence rather
than from a schema, which is what a GraphRAG pipeline falls back to when there is
no ontology. Scoring switches to whether the known answer appears in the retrieved
context: coarser than fact-level answerability, but it needs no annotation beyond
the answer itself, and it is applied identically to every system.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from graphdecide.analysis.stats import recommend_system
from graphdecide.config import RetrievalConfig
from graphdecide.graphs.store import GraphStore
from graphdecide.retrievers.bm25 import BM25Retriever
from graphdecide.retrievers.dense import DenseRetriever
from graphdecide.retrievers.graph import GraphRetriever
from graphdecide.retrievers.hybrid import HybridRetriever
from graphdecide.schema import Chunk, Triple
from graphdecide.textutil import normalize

_SENT = re.compile(r"(?<=[.!?])\s+")
# A capitalised run, an acronym, or a token containing a digit.
# A connector word only continues a name when a capitalised word follows it, so
# "PostgreSQL and Redis" yields two names rather than one trailing "PostgreSQL and".
_PROPER = re.compile(
    r"\b(?:[A-Z][\w'-]*(?:\s+(?:of|the|de|van)\s+[A-Z][\w'-]*|\s+[A-Z][\w'-]*)*"
    r"|[A-Z]{2,}|\w*\d[\w-]*)\b"
)
_STOP_STARTS = {
    "The", "This", "That", "These", "Those", "A", "An", "It", "He", "She", "They",
    "We", "You", "I", "There", "Here", "When", "Where", "What", "Which", "If",
    "After", "Before", "However", "But", "And", "In", "On", "At", "For", "To",
}


def detect_entities(text: str, min_len: int = 3) -> list[str]:
    found: list[str] = []
    for match in _PROPER.finditer(text):
        span = match.group(0).strip()
        if len(span) < min_len or span in _STOP_STARTS:
            continue
        first = span.split()[0]
        if first in _STOP_STARTS and len(span.split()) == 1:
            continue
        if span not in found:
            found.append(span)
    return found


def build_cooccurrence_graph(
    chunks: list[Chunk], max_entities: int = 4000
) -> tuple[GraphStore, dict[str, str], dict[str, int]]:
    counts: dict[str, int] = {}
    per_sentence: list[tuple[str, list[str]]] = []
    for chunk in chunks:
        for sentence in _SENT.split(chunk.full_text()):
            ents = detect_entities(sentence)
            if ents:
                per_sentence.append((chunk.id, ents))
                for e in ents:
                    counts[e] = counts.get(e, 0) + 1

    # Keep the most frequent entities: rare one-off spans are usually noise.
    keep = {
        name
        for name, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:max_entities]
        if counts[name] >= 1
    }
    entity_types = {name: "entity" for name in keep}
    triples: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    for chunk_id, ents in per_sentence:
        kept = [e for e in ents if e in keep]
        for i, head in enumerate(kept):
            for tail in kept[i + 1 :]:
                key = (head, "co_occurs_with", tail)
                if key not in seen:
                    seen.add(key)
                    triples.append(Triple(head, "co_occurs_with", tail, chunk_id))
    alias_index = {name.lower(): name for name in keep}
    store = GraphStore.from_triples(triples, entity_types, alias_index)
    stats = {"entities": len(keep), "edges": len(triples)}
    return store, entity_types, stats


def _answer_in_context(context: str, answers: list[str]) -> float:
    """1.0 if every known answer string appears in the retrieved context."""
    if not answers:
        return float("nan")
    haystack = normalize(context)
    hits = sum(1 for a in answers if normalize(a) and normalize(a) in haystack)
    return hits / len(answers)


def run_user_benchmark(
    passages: list[str], questions: list[dict[str, Any]], max_hops: int = 2
) -> dict[str, Any]:
    chunks = [
        Chunk(id=f"u{i:05d}", title=f"Passage {i + 1}", text=text.strip(), doc_id=f"u{i:05d}")
        for i, text in enumerate(passages)
        if text and text.strip()
    ]
    if not chunks:
        raise ValueError("no non-empty passages")

    parsed: list[tuple[str, list[str]]] = []
    for item in questions:
        text = (item.get("question") or item.get("text") or "").strip()
        answers = item.get("answers") or ([item["answer"]] if item.get("answer") else [])
        if text and answers:
            parsed.append((text, [str(a) for a in answers]))
    if not parsed:
        raise ValueError("each question needs a 'question' field and 'answers' (or 'answer')")

    store, entity_types, graph_stats = build_cooccurrence_graph(chunks)
    retrieval = RetrievalConfig(max_hops=max_hops)
    dense, lexical = DenseRetriever("lsa"), BM25Retriever()
    graph = GraphRetriever(store, max_hops)
    for retriever in (dense, lexical, graph):
        retriever.index(chunks)
    hybrid = HybridRetriever(dense, lexical, graph, retrieval.rrf_k, 0.2)
    hybrid.index(chunks)

    systems = {"bm25": lexical, "vector": dense, "graph": graph, "hybrid": hybrid}
    scores: dict[str, list[float]] = {name: [] for name in systems}
    tokens: dict[str, list[float]] = {name: [] for name in systems}
    latency: dict[str, list[float]] = {name: [] for name in systems}
    per_question: list[dict[str, Any]] = []

    for text, answers in parsed:
        entry: dict[str, Any] = {"question": text, "answers": answers, "scores": {}}
        for name, retriever in systems.items():
            result = retriever.retrieve(text, retrieval)
            score = _answer_in_context(result.context, answers)
            scores[name].append(score)
            tokens[name].append(result.context_tokens)
            latency[name].append(result.latency_ms)
            entry["scores"][name] = round(score, 3)
        per_question.append(entry)

    verdict = recommend_system({k: np.array(v) for k, v in scores.items()}, floor=0.1)
    return {
        "n_passages": len(chunks),
        "n_questions": len(parsed),
        "graph": graph_stats,
        "metric": "answer_in_context",
        "means": {k: round(float(np.mean(v)), 4) for k, v in scores.items()},
        "context_tokens": {k: round(float(np.mean(v)), 1) for k, v in tokens.items()},
        "latency_ms": {k: round(float(np.mean(v)), 2) for k, v in latency.items()},
        "recommended": verdict["recommended"],
        "best": verdict["best"],
        "ties": verdict["ties"],
        "per_question": per_question[:100],
        "caveats": [
            "Scoring checks whether the known answer string appears in the retrieved "
            "context. It cannot tell a correct retrieval from a lucky string match.",
            "With no ontology the graph is built from entity co-occurrence, which is "
            "weaker than a schema-driven graph. Treat the graph row as a lower bound.",
            "Entities come from a proper-noun detector, so lowercase domain terms are "
            "missed.",
        ],
    }
