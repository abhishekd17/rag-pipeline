"""LLM-powered response generation with context grounding."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import structlog

from src.config import GenerationConfig
from src.retrieval.hybrid import RetrievedContext

logger = structlog.get_logger(__name__)


@dataclass
class GenerationResult:
    answer: str
    model: str
    contexts_used: int
    latency_ms: float
    token_usage: dict[str, int] = field(default_factory=dict)


class LLMGenerator:
    """Generate grounded answers from retrieved context using an LLM."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()
        self._client = self._init_client()

    def _init_client(self):
        if self.config.provider == "openai":
            from openai import OpenAI

            return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        raise ValueError(f"Unsupported provider: {self.config.provider}")

    def generate(self, query: str, contexts: list[RetrievedContext]) -> GenerationResult:
        """Generate an answer grounded in retrieved contexts."""
        start = time.perf_counter()

        context_block = self._format_contexts(contexts)
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_block}\n\n"
                    f"Question: {query}\n\n"
                    f"Answer based on the context above:"
                ),
            },
        ]

        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        answer = response.choices[0].message.content or ""
        latency_ms = (time.perf_counter() - start) * 1000

        token_usage = {}
        if response.usage:
            token_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        result = GenerationResult(
            answer=answer,
            model=self.config.model,
            contexts_used=len(contexts),
            latency_ms=round(latency_ms, 2),
            token_usage=token_usage,
        )

        logger.info(
            "generation_complete",
            model=self.config.model,
            contexts=len(contexts),
            latency_ms=result.latency_ms,
            tokens=token_usage.get("total_tokens", 0),
        )
        return result

    def _format_contexts(self, contexts: list[RetrievedContext]) -> str:
        """Format retrieved contexts into a numbered block for the prompt."""
        parts: list[str] = []
        for i, ctx in enumerate(contexts, 1):
            source = f" [Source: {ctx.source}]" if ctx.source else ""
            parts.append(f"[{i}]{source}\n{ctx.content}")
        return "\n\n".join(parts)
