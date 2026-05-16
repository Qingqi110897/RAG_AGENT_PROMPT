from __future__ import annotations

import re

from .models import Chunk, RawDoc


def clean_text(text: str) -> str:
    text = text.replace("\u3000", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    noise_patterns = [r"版权所有", r"第\s*\d+\s*页"]
    for p in noise_patterns:
        text = re.sub(p, "", text)
    return text.strip()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= overlap:
        raise ValueError("chunk size must be greater than overlap")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(doc: RawDoc, chunk_size: int, overlap: int) -> list[Chunk]:
    cleaned = clean_text(doc.content)
    parts = chunk_text(cleaned, chunk_size, overlap)
    out: list[Chunk] = []
    for i, part in enumerate(parts, start=1):
        out.append(
            Chunk(
                chunk_id=f"{doc.doc_id}_c{i}",
                doc_id=doc.doc_id,
                title=doc.title,
                source=doc.source,
                created_at=doc.created_at,
                page=1,
                text=part,
            )
        )
    return out
