"""Okapi BM25, implemented directly to avoid a dependency and keep it auditable."""

from __future__ import annotations

import math
import time
from collections import Counter

from graphdecide.retrievers.base import Retriever
from graphdecide.schema import Chunk
from graphdecide.textutil import tokenize


class BM25Retriever(Retriever):
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.name = "bm25"
        self.k1 = k1
        self.b = b
        self._chunks_by_id: dict[str, Chunk] = {}
        self.ids: list[str] = []
        self.doc_freqs: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0

    def index(self, chunks: list[Chunk]) -> float:
        start = time.perf_counter()
        self._chunks_by_id = {c.id: c for c in chunks}
        self.ids = [c.id for c in chunks]
        self.doc_freqs = [Counter(tokenize(c.full_text())) for c in chunks]
        self.doc_len = [sum(f.values()) for f in self.doc_freqs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        df: Counter = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()
        }
        return time.perf_counter() - start

    def rank(self, question: str, top_k: int) -> list[tuple[str, float]]:
        terms = tokenize(question)
        scores: list[tuple[str, float]] = []
        for i, freqs in enumerate(self.doc_freqs):
            length = self.doc_len[i]
            score = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / max(1e-9, self.avgdl))
                score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            if score > 0:
                scores.append((self.ids[i], score))
        scores.sort(key=lambda kv: -kv[1])
        return scores[:top_k]
