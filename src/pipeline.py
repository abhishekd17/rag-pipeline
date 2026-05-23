"""Core RAG pipeline orchestrating retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from src.config import PipelineConfig
from src.embeddings.encoder import EmbeddingEncoder
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.loader import Document
from src.retrieval.hybrid import HybridRetriever, RetrievedContext
from src.vectorstore.store import VectorStore
from src.generation.llm import LLMGenerator

logger = structlog.get_logger(__name__)


@dataclass
class QueryResult:
    answer: str
    contexts: list[RetrievedContext]
    model: str
    latency_ms: float
    token_usage: dict[str, int] = field(default_factory=dict)


class RAGPipeline:
    """End-to-end RAG pipeline: ingest → retrieve → generate."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self._encoder = EmbeddingEncoder(self.config.embeddings)
        self._store = VectorStore(self.config.vectorstore)
        self._chunker = RecursiveChunker(self.config.chunking)
        self._retriever = HybridRetriever(
            self._store, self._encoder, self.config.retrieval
        )
        self._generator = LLMGenerator(self.config.generation)
        self._reranker = None

        if self.config.retrieval.rerank:
            from src.retrieval.reranker import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.config.retrieval.rerank_model)

        logger.info("rag_pipeline_initialized")

    @property
    def document_count(self) -> int:
        return self._store.count

    def ingest_text(self, text: str, metadata: dict | None = None) -> dict:
        """Ingest raw text into the pipeline."""
        doc = Document(content=text, metadata=metadata or {})
        chunks = self._chunker.chunk_text(text, doc_id=doc.doc_id, metadata=doc.metadata)

        texts = [c.content for c in chunks]
        embeddings = self._encoder.encode_batch(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self._store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

        # Update BM25 index
        self._retriever.index_corpus(texts)

        return {"chunks": len(chunks), "doc_id": doc.doc_id}

    def ingest_documents(self, documents: list[Document]) -> dict:
        """Ingest multiple documents into the pipeline."""
        total_chunks = 0
        all_texts: list[str] = []

        for doc in documents:
            chunks = self._chunker.chunk_text(
                doc.content, doc_id=doc.doc_id, metadata=doc.metadata
            )
            texts = [c.content for c in chunks]
            embeddings = self._encoder.encode_batch(texts)
            ids = [c.chunk_id for c in chunks]
            metadatas = [c.metadata for c in chunks]

            self._store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
            all_texts.extend(texts)
            total_chunks += len(chunks)

        self._retriever.index_corpus(all_texts)

        logger.info("batch_ingest_complete", documents=len(documents), chunks=total_chunks)
        return {"documents": len(documents), "chunks": total_chunks}

    def query(self, question: str, top_k: int | None = None) -> QueryResult:
        """Execute the full RAG pipeline: retrieve → rerank → generate."""
        k = top_k or self.config.retrieval.final_k

        # Retrieve
        contexts = self._retriever.retrieve(question, top_k=self.config.retrieval.top_k)

        # Re-rank
        if self._reranker and contexts:
            contexts = self._reranker.rerank(question, contexts, top_k=k)
        else:
            contexts = contexts[:k]

        # Generate
        result = self._generator.generate(question, contexts)

        return QueryResult(
            answer=result.answer,
            contexts=contexts,
            model=result.model,
            latency_ms=result.latency_ms,
            token_usage=result.token_usage,
        )

    def reset(self) -> None:
        """Clear all stored data."""
        self._store.reset()
        self._retriever = HybridRetriever(
            self._store, self._encoder, self.config.retrieval
        )
        logger.info("pipeline_reset")
