"""graphdecide: when is a knowledge graph worth it for RAG?

A controlled benchmark that varies question type, corpus size and graph quality,
measures vector RAG / GraphRAG / hybrid under an equal context budget, and fits an
interpretable decision rule for choosing between them.
"""

__version__ = "0.1.0"

from graphdecide.schema import Chunk, Corpus, Question, Triple  # noqa: F401
