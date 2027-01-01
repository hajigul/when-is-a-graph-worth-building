"""Scoring.

The headline metric is *answerability*: can the gold facts behind a question be
recovered from the context the retriever produced? It is measured at the level of
facts rather than passages, because a graph system can hand a fact to the model
directly while a passage system must find the paragraph that states it. Measuring
facts puts both on the same footing.

Answerability deliberately does not depend on a generator. A weak model can fail
on a context that contains everything it needs, and a strong one can guess without
any evidence at all; neither tells you whether the retriever did its job. Scores
for a real generator are available through the optional Ollama reader and are
reported separately.
"""

from __future__ import annotations

from graphdecide.graphs.extract import extract_graph
from graphdecide.retrievers.base import parse_facts
from graphdecide.schema import Chunk, Question, RetrievalResult
from graphdecide.textutil import normalize, tokenize


# --------------------------------------------------------------- retrieval
def chunk_metrics(question: Question, result: RetrievalResult) -> dict[str, float]:
    gold = set(question.gold_chunks)
    got = set(result.chunk_ids)
    if not gold:
        return {"chunk_sufficiency": 0.0, "chunk_recall": 0.0, "chunk_precision": 0.0}
    hit = len(gold & got)
    return {
        "chunk_sufficiency": float(gold <= got),
        "chunk_recall": hit / len(gold),
        "chunk_precision": hit / len(got) if got else 0.0,
    }


def recover_facts(
    result: RetrievalResult,
    chunks_by_id: dict[str, Chunk],
    alias_index: dict[str, str],
    entity_types: dict[str, str],
) -> set[tuple[str, str, str]]:
    """Every fact a perfect reader could take from this context.

    That is the facts block the retriever supplied, plus whatever can be read out
    of the passages it retrieved.
    """
    recovered = {t.key() for t in parse_facts(result.context)}
    passages = [chunks_by_id[cid] for cid in result.chunk_ids if cid in chunks_by_id]
    if passages:
        for triple in extract_graph(passages, alias_index, entity_types):
            recovered.add(triple.key())
    return recovered


def answer_metrics(
    question: Question, recovered: set[tuple[str, str, str]]
) -> dict[str, float]:
    gold = {t.key() for t in question.gold_triples}
    if not gold:
        return {"answerable": 0.0, "fact_recall": 0.0}
    hit = len(gold & recovered)
    return {"answerable": float(gold <= recovered), "fact_recall": hit / len(gold)}


# ------------------------------------------------------------ generated text
def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = 0
    gold_left = list(gold_tokens)
    for token in pred_tokens:
        if token in gold_left:
            gold_left.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _split_items(text: str) -> list[str]:
    raw = text.replace("\n", ",").replace(";", ",").split(",")
    return [normalize(r) for r in raw if normalize(r)]


def score_prediction(question: Question, prediction: str) -> dict[str, float]:
    """Score a generated answer. Used only when a real reader is enabled."""
    pred = (prediction or "").strip()
    kind = question.answer_kind

    if kind == "span":
        best_em, best_f1 = 0.0, 0.0
        for gold in question.answers:
            g, p = normalize(gold), normalize(pred)
            best_em = max(best_em, float(g == p or g in p))
            best_f1 = max(best_f1, _f1(tokenize(p), tokenize(g)))
        return {"em": best_em, "f1": best_f1}

    if kind == "bool":
        gold = normalize(question.answers[0])
        low = normalize(pred)
        said_yes = low.startswith("yes") or " yes" in low
        said_no = low.startswith("no") or " no" in low
        if said_yes == said_no:  # both or neither: no clear answer
            return {"em": 0.0, "f1": 0.0}
        got = "yes" if said_yes else "no"
        return {"em": float(got == gold), "f1": float(got == gold)}

    if kind == "count":
        digits = [w for w in tokenize(pred) if w.isdigit()]
        got = digits[0] if digits else ""
        ok = float(got == normalize(question.answers[0]))
        return {"em": ok, "f1": ok}

    # set
    gold_items = {normalize(a) for a in question.answers}
    pred_items = set(_split_items(pred))
    # An item counts if the prediction names it, so that extra words do not punish.
    hit = sum(1 for g in gold_items if any(g in p or p in g for p in pred_items))
    if not pred_items:
        return {"em": 0.0, "f1": 0.0}
    precision = hit / len(pred_items)
    recall = hit / len(gold_items)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"em": float(hit == len(gold_items) and len(pred_items) == len(gold_items)), "f1": f1}


# --------------------------------------------------------------------- cost
def cost_usd(context_tokens: int, usd_per_1k: float) -> float:
    return context_tokens / 1000.0 * usd_per_1k


def build_cost_usd(n_chunks: int, tokens_per_chunk: int, usd_per_1k: float) -> float:
    """One-off cost of having a model read the corpus to build a graph."""
    return n_chunks * tokens_per_chunk / 1000.0 * usd_per_1k
