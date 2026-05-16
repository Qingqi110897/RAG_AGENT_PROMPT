from __future__ import annotations

import json
from pathlib import Path

from .models import IndexedChunk


def save_index(path: Path, items: list[IndexedChunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json(ensure_ascii=False) + "\n")


def load_index(path: Path) -> list[IndexedChunk]:
    if not path.exists():
        return []
    out: list[IndexedChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            out.append(IndexedChunk.model_validate(json.loads(line)))
    return out
