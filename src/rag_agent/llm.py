from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from .config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
from .models import RetrievalHit


class LLMProvider(ABC):
    @abstractmethod
    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        raise NotImplementedError

    def answer_stream(self, question: str, prompt: str, hits: list[RetrievalHit]) -> Iterator[str]:
        yield self.answer(question, prompt, hits)


class LocalRuleLLM(LLMProvider):
    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        if not hits:
            return "结论：资料中未提供足够信息。\n依据：未检索到有效片段。\n来源：无"
        top = hits[0]
        sources = [f"- {h.chunk.title}({h.chunk.chunk_id})" for h in hits]
        return (
            f"结论：根据检索结果，最相关内容来自《{top.chunk.title}》，可直接回答该问题。\n"
            f"依据：命中片段得分最高（score={top.score:.3f}），并且包含与问题高度重合的关键词。\n"
            f"来源：\n" + "\n".join(sources)
        )


class OpenAIResponsesLLM(LLMProvider):
    def __init__(self) -> None:
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai package not installed; please pip install -r requirements.txt") from e

        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is empty; please set environment variable")

        kwargs = {"api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        self.client = OpenAI(**kwargs)

    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        resp = self.client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.2,
        )
        text = getattr(resp, "output_text", None)
        if text:
            return text
        return str(resp)

    def answer_stream(self, question: str, prompt: str, hits: list[RetrievalHit]) -> Iterator[str]:
        with self.client.responses.stream(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.2,
        ) as stream:
            for event in stream:
                et = getattr(event, "type", "")
                if et == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        yield delta
            final_response = stream.get_final_response()
            if not final_response:
                return


def build_llm_provider(name: str) -> LLMProvider:
    if name == "local":
        return LocalRuleLLM()
    if name == "openai":
        return OpenAIResponsesLLM()
    raise ValueError(f"unsupported llm provider: {name}")
