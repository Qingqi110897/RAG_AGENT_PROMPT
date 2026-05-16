from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        raise NotImplementedError


class LocalHashEmbedding(EmbeddingProvider):
    def __init__(self, dim: int = 768):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in text.lower().replace("\n", " ").split(" ") if t]

    def _hash_token(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            prefix = "query:" if is_query else "doc:"
            tokens = self._tokenize(prefix + text)
            if not tokens:
                continue
            for token in tokens:
                idx = self._hash_token(token)
                mat[i, idx] += 1.0
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat


def build_embedding_provider(name: str) -> EmbeddingProvider:
    if name == "local":
        return LocalHashEmbedding()
    raise ValueError(f"unsupported embedding provider: {name}")
