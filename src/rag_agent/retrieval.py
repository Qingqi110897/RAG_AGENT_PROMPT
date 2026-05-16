from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .config import VECTOR_BACKEND
from .embeddings import EmbeddingProvider
from .milvus_store import search_vector
from .models import IndexedChunk, RetrievalHit


@dataclass
class Retriever:
    items: list[IndexedChunk]
    embedding: EmbeddingProvider

    def __post_init__(self) -> None:
        self.doc_vectors = np.array([x.vector for x in self.items], dtype=np.float32)
        self.bm25_corpus = [self._tokenize(x.chunk.text) for x in self.items]
        self.bm25 = BM25Okapi(self.bm25_corpus) if self.items else None

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in text.lower().replace("\n", " ").split(" ") if t]

    def _vector_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if len(self.items) == 0:
            return []
        qv = self.embedding.embed([query], is_query=True)[0]
        if VECTOR_BACKEND == "milvus":
            return search_vector(qv.tolist(), top_k=top_k)

        sims = self.doc_vectors @ qv
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in idx]

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(self._tokenize(query))
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def _rrf(self, a: list[tuple[int, float]], b: list[tuple[int, float]], k: int = 60) -> list[int]:
        ranks: dict[int, float] = {}
        for rank, (doc_id, _) in enumerate(a, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (k + rank)
        for rank, (doc_id, _) in enumerate(b, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (k + rank)
        return [x[0] for x in sorted(ranks.items(), key=lambda z: z[1], reverse=True)]

    def _rerank_score(self, query: str, chunk_text: str) -> float:
        q_tokens = set(self._tokenize(query))
        c_tokens = set(self._tokenize(chunk_text))
        if not q_tokens:
            return 0.0
        overlap = len(q_tokens.intersection(c_tokens)) / len(q_tokens)
        return overlap

    def search(self, query: str, top_k: int = 8, final_k: int = 3) -> list[RetrievalHit]:
        vec_hits = self._vector_search(query, top_k=top_k)
        kw_hits = self._bm25_search(query, top_k=top_k)
        merged_ids = self._rrf(vec_hits, kw_hits)[: top_k * 2]

        reranked: list[tuple[int, float]] = []
        for idx in merged_ids:
            score = self._rerank_score(query, self.items[idx].chunk.text)
            reranked.append((idx, score))
        reranked.sort(key=lambda x: x[1], reverse=True)

        output: list[RetrievalHit] = []
        for idx, score in reranked[:final_k]:
            output.append(
                RetrievalHit(
                    chunk=self.items[idx].chunk,
                    score=score,
                    metadata={"stage": "hybrid+rerank"},
                )
            )
        return output
