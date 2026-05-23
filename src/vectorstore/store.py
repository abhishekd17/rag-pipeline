"""ChromaDB-backed vector store with HNSW indexing."""

from __future__ import annotations

from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings
import structlog

from src.config import VectorStoreConfig

logger = structlog.get_logger(__name__)


@dataclass
class SearchResult:
    document: str
    score: float
    metadata: dict = field(default_factory=dict)
    doc_id: str = ""


class VectorStore:
    """Persistent vector store backed by ChromaDB."""

    def __init__(self, config: VectorStoreConfig | None = None) -> None:
        config = config or VectorStoreConfig()
        self._client = chromadb.Client(
            Settings(
                persist_directory=config.persist_directory,
                anonymized_telemetry=False,
            )
        )
        self._collection = self._client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": config.distance_metric},
        )
        logger.info(
            "vectorstore_initialized",
            collection=config.collection_name,
            metric=config.distance_metric,
        )

    @property
    def count(self) -> int:
        """Number of documents in the collection."""
        return self._collection.count()

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add documents with embeddings to the store."""
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("documents_added", count=len(ids), total=self.count)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[SearchResult]:
        """Search for similar documents using vector similarity."""
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        search_results: list[SearchResult] = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                score = 1.0 - (results["distances"][0][i] if results["distances"] else 0.0)
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                doc_id = results["ids"][0][i] if results["ids"] else ""
                search_results.append(
                    SearchResult(
                        document=doc,
                        score=score,
                        metadata=metadata,
                        doc_id=doc_id,
                    )
                )

        logger.debug("search_completed", results=len(search_results), top_k=top_k)
        return search_results

    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID."""
        self._collection.delete(ids=ids)
        logger.info("documents_deleted", count=len(ids))

    def reset(self) -> None:
        """Clear the entire collection."""
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name
        )
        logger.info("collection_reset")
