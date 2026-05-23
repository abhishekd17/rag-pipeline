"""Hybrid retrieval combining dense vector search with BM25 sparse retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi
import structlog

from src.config import RetrievalConfig
from src.embeddings.encoder import EmbeddingEncoder
from src.vectorstore.store import VectorStore, SearchResult

logger = structlog.get_logger(__name__)


@dataclass
class RetrievedContext:
    content: str
    score: float
    source: str = ""
    metadata: dict = field(default_factory=dict)


class HybridRetriever:
    """Combines dense vector search with BM25 sparse retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        encoder: EmbeddingEncoder,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.encoder = encoder
        self.config = config or RetrievalConfig()
        self._corpus: list[str] = []
        self._bm25: BM25Okapi | None = None

    def index_corpus(self, documents: list[str]) -> None:
        """Build BM25 index for sparse retrieval."""
        self._corpus = documents
        tokenized = [doc.lower().split() for doc in documents]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("bm25_index_built", corpus_size=len(documents))

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedContext]:
        """Execute hybrid retrieval: dense + sparse with RRF fusion."""
        k = top_k or self.config.top_k

        # Dense retrieval via vector store
        query_embedding = self.encoder.encode(query).tolist()
        dense_results = self.vector_store.search(query_embedding, top_k=k)

        if not self.config.hybrid.enabled or self._bm25 is None:
            return self._to_contexts(dense_results)

        # Sparse retrieval via BM25
        sparse_results = self._bm25_search(query, top_k=k)

        # Reciprocal Rank Fusion
        alpha = self.config.hybrid.alpha
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results, alpha)

        logger.info(
            "hybrid_retrieval_done",
            query_len=len(query),
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            fused_count=len(fused),
        )
        return fused[:k]

    def _bm25_search(self, query: str, top_k: int) -> list[SearchResult]:
        """Perform BM25 search over the indexed corpus."""
        if self._bm25 is None:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[SearchResult] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(
                    SearchResult(
                        document=self._corpus[idx],
                        score=float(scores[idx]),
                        metadata={"retrieval_method": "bm25"},
                    )
                )
        return results

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[SearchResult],
        sparse_results: list[SearchResult],
        alpha: float,
        k: int = 60,
    ) -> list[RetrievedContext]:
        """Fuse rankings using Reciprocal Rank Fusion (RRF)."""
        doc_scores: dict[str, float] = {}
        doc_data: dict[str, SearchResult] = {}

        for rank, result in enumerate(dense_results):
            key = result.document[:100]
            rrf_score = alpha * (1.0 / (k + rank + 1))
            doc_scores[key] = doc_scores.get(key, 0) + rrf_score
            doc_data[key] = result

        for rank, result in enumerate(sparse_results):
            key = result.document[:100]
            rrf_score = (1 - alpha) * (1.0 / (k + rank + 1))
            doc_scores[key] = doc_scores.get(key, 0) + rrf_score
            if key not in doc_data:
                doc_data[key] = result

        sorted_keys = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)

        contexts: list[RetrievedContext] = []
        for key in sorted_keys:
            result = doc_data[key]
            contexts.append(
                RetrievedContext(
                    content=result.document,
                    score=doc_scores[key],
                    source=result.metadata.get("source", ""),
                    metadata=result.metadata,
                )
            )
        return contexts

    def _to_contexts(self, results: list[SearchResult]) -> list[RetrievedContext]:
        """Convert SearchResults to RetrievedContexts."""
        return [
            RetrievedContext(
                content=r.document,
                score=r.score,
                source=r.metadata.get("source", ""),
                metadata=r.metadata,
            )
            for r in results
        ]
