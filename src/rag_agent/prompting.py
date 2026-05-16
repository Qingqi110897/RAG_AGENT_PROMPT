from __future__ import annotations

from .models import RetrievalHit


SYSTEM_PROMPT = """你是企业知识库助手。
请严格基于提供的参考资料回答。
如果资料不足，请明确回答：资料中未提供足够信息。
输出要求：
1) 先给简洁结论
2) 再给依据
3) 最后给来源列表
"""


def build_context(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        blocks.append(
            f"[片段{i}] 来源:{c.source} | 文档:{c.title} | chunk_id:{c.chunk_id}\n{c.text}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: list[RetrievalHit]) -> str:
    ctx = build_context(hits)
    return (
        f"{SYSTEM_PROMPT}\n"
        f"参考资料:\n{ctx}\n\n"
        f"用户问题: {question}\n"
        "请输出: 结论、依据、来源。"
    )
