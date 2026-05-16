from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DOCS_PATH = DATA_DIR / "kb_docs.jsonl"
INDEX_PATH = DATA_DIR / "rag_index.jsonl"

CHUNK_SIZE = 420
CHUNK_OVERLAP = 80
TOP_K = 8
FINAL_K = 3

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-gv8tzwR9Y5K8F082C1jz7CG4ALepV0jcE69Ki7EVS4N966gn")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://www.dmxapi.cn/v1")

# Vector backend
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "milvus")
MILVUS_URI = os.getenv("MILVUS_URI", str(Path(tempfile.gettempdir()) / f"rag_milvus_demo_{os.getpid()}.db"))
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "rag_chunks")
MILVUS_DIM = int(os.getenv("MILVUS_DIM", "768"))
