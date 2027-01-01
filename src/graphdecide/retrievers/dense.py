"""Dense retrieval with a pluggable encoder.

Two encoders ship:

* `lsa` - TF-IDF followed by truncated SVD. No model download, deterministic, and
  it runs anywhere, so continuous-integration runs and the committed results are
  reproducible on any machine.
* `minilm` / `bge-small` - sentence-transformers. On Apple Silicon these use the
  MPS backend. Pass `encoder: minilm` in a config to reproduce the sweep with
  neural embeddings.
"""

from __future__ import annotations

import time

import numpy as np

from graphdecide.retrievers.base import Retriever
from graphdecide.schema import Chunk

ST_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}


class LsaEncoder:
    """TF-IDF + SVD. Fitted on the corpus, so it needs no pretrained weights."""

    name = "lsa"

    def __init__(self, dim: int = 192, seed: int = 0):
        self.dim = dim
        self.seed = seed
        self._pipe = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        dim = max(2, min(self.dim, len(texts) - 1))
        self._pipe = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1),
            TruncatedSVD(n_components=dim, random_state=self.seed),
            Normalizer(copy=False),
        )
        return self._pipe.fit_transform(texts).astype(np.float32)

    def transform(self, texts: list[str]) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("encoder not fitted")
        return self._pipe.transform(texts).astype(np.float32)


class SentenceTransformerEncoder:
    """Neural embeddings. Requires the optional `neural` extra."""

    def __init__(self, model_name: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


def make_encoder(name: str, dim: int = 192, seed: int = 0):
    if name == "lsa":
        return LsaEncoder(dim=dim, seed=seed)
    if name in ST_MODELS:
        return SentenceTransformerEncoder(ST_MODELS[name])
    raise ValueError(f"unknown encoder {name!r}; choose from lsa, {', '.join(ST_MODELS)}")


class DenseRetriever(Retriever):
    def __init__(self, encoder_name: str = "lsa", dim: int = 192, seed: int = 0):
        self.name = "vector"
        self.encoder = make_encoder(encoder_name, dim=dim, seed=seed)
        self.encoder_name = encoder_name
        self._chunks_by_id: dict[str, Chunk] = {}
        self.ids: list[str] = []
        self.matrix: np.ndarray | None = None

    def index(self, chunks: list[Chunk]) -> float:
        start = time.perf_counter()
        self._chunks_by_id = {c.id: c for c in chunks}
        self.ids = [c.id for c in chunks]
        self.matrix = self.encoder.fit_transform([c.full_text() for c in chunks])
        return time.perf_counter() - start

    def rank(self, question: str, top_k: int) -> list[tuple[str, float]]:
        if self.matrix is None:
            raise RuntimeError("index() must be called first")
        query = self.encoder.transform([question])[0]
        sims = self.matrix @ query
        order = np.argsort(-sims)[:top_k]
        return [(self.ids[i], float(sims[i])) for i in order]
