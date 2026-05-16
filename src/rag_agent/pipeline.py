from __future__ import annotations

import json
from typing import Iterator

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_PROVIDER,
    FINAL_K,
    INDEX_PATH,
    LLM_PROVIDER,
    RAW_DOCS_PATH,
    TOP_K,
)
from .embeddings import build_embedding_provider
from .index_store import load_index, save_index
from .llm import build_llm_provider
from .milvus_store import rebuild_collection
from .models import IndexedChunk, RawDoc
from .preprocessing import build_chunks
from .prompting import build_prompt
from .retrieval import Retriever


def load_raw_docs() -> list[RawDoc]:
    docs: list[RawDoc] = []
    with RAW_DOCS_PATH.open("r", encoding="utf-8-sig") as f:
        for line in f:
            docs.append(RawDoc.model_validate(json.loads(line)))
    return docs


def build_index() -> list[IndexedChunk]:
    emb = build_embedding_provider(EMBEDDING_PROVIDER)
    docs = load_raw_docs()
    chunks = []
    for d in docs:
        chunks.extend(build_chunks(d, CHUNK_SIZE, CHUNK_OVERLAP))
    vectors = emb.embed([c.text for c in chunks], is_query=False)
    indexed = [IndexedChunk(chunk=c, vector=vectors[i].tolist()) for i, c in enumerate(chunks)]
    save_index(INDEX_PATH, indexed)
    rebuild_collection([x.vector for x in indexed])
    return indexed


def _prepare(question: str):
    emb = build_embedding_provider(EMBEDDING_PROVIDER)
    llm = build_llm_provider(LLM_PROVIDER)
    items = load_index(INDEX_PATH)
    if not items:
        items = build_index()
    retriever = Retriever(items=items, embedding=emb)
    hits = retriever.search(question, top_k=TOP_K, final_k=FINAL_K)
    prompt = build_prompt(question, hits)
    return llm, hits, prompt


def rag_retrieve(question: str) -> dict:
    emb = build_embedding_provider(EMBEDDING_PROVIDER)
    items = load_index(INDEX_PATH)
    if not items:
        items = build_index()
    retriever = Retriever(items=items, embedding=emb)
    hits = retriever.search(question, top_k=TOP_K, final_k=FINAL_K)
    return {
        "question": question,
        "hits": [h.model_dump() for h in hits],
    }


def rag_answer(question: str) -> dict:
    llm, hits, prompt = _prepare(question)
    answer = llm.answer(question, prompt, hits)
    return {
        "question": question,
        "answer": answer,
        "hits": [h.model_dump() for h in hits],
        "prompt_preview": prompt[:1200],
    }


def rag_answer_stream(question: str) -> Iterator[str]:
    llm, hits, prompt = _prepare(question)
    for delta in llm.answer_stream(question, prompt, hits):
        yield delta
