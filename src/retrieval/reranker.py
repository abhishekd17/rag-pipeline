"""Cross-encoder re-ranking for improved retrieval precision."""

from __future__ import annotations

import structlog

from src.retrieval.hybrid import RetrievedContext

logger = structlog.get_logger(__name__)


class CrossEncoderReranker:
    """Re-rank retrieved documents using a cross-encoder model for better precision."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        self._model_name = model_name
        logger.info("reranker_loaded", model=model_name)

    def rerank(
        self, query: str, contexts: list[RetrievedContext], top_k: int = 5
    ) -> list[RetrievedContext]:
        """Re-rank contexts by cross-encoder relevance score."""
        if not contexts:
            return []

        pairs = [(query, ctx.content) for ctx in contexts]
        scores = self._model.predict(pairs)

        scored_contexts = list(zip(contexts, scores))
        scored_contexts.sort(key=lambda x: x[1], reverse=True)

        reranked: list[RetrievedContext] = []
        for ctx, score in scored_contexts[:top_k]:
            reranked.append(
                RetrievedContext(
                    content=ctx.content,
                    score=float(score),
                    source=ctx.source,
                    metadata={**ctx.metadata, "rerank_score": float(score)},
                )
            )

        logger.info(
            "reranking_done",
            input_count=len(contexts),
            output_count=len(reranked),
            top_score=round(float(scores[0]) if len(scores) > 0 else 0, 4),
        )
        return reranked
