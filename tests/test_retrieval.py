"""Tests for the hybrid retrieval module."""

import pytest
import numpy as np

from src.config import RetrievalConfig, VectorStoreConfig, EmbeddingConfig
from src.retrieval.hybrid import HybridRetriever, RetrievedContext
from src.vectorstore.store import VectorStore, SearchResult


class MockEncoder:
    """Mock encoder for testing."""

    def encode(self, text: str) -> np.ndarray:
        return np.random.rand(384).astype(np.float32)

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        return [np.random.rand(384).tolist() for _ in texts]


class MockVectorStore:
    """Mock vector store for testing retrieval logic."""

    def __init__(self, results: list[SearchResult]):
        self._results = results

    def search(self, query_embedding, top_k=10, where=None):
        return self._results[:top_k]

    @property
    def count(self):
        return len(self._results)


@pytest.fixture
def mock_results():
    return [
        SearchResult(document="Document about machine learning", score=0.95, metadata={"source": "ml.pdf"}),
        SearchResult(document="Document about deep learning", score=0.88, metadata={"source": "dl.pdf"}),
        SearchResult(document="Document about natural language", score=0.82, metadata={"source": "nlp.pdf"}),
    ]


@pytest.fixture
def retriever(mock_results):
    store = MockVectorStore(mock_results)
    encoder = MockEncoder()
    config = RetrievalConfig(top_k=10, hybrid=type("H", (), {"enabled": False, "alpha": 0.7, "sparse_method": "bm25"})())
    return HybridRetriever(store, encoder, config)


def test_dense_retrieval_returns_contexts(retriever):
    results = retriever.retrieve("What is machine learning?")
    assert len(results) > 0
    assert all(isinstance(r, RetrievedContext) for r in results)


def test_retrieval_preserves_scores(retriever):
    results = retriever.retrieve("query")
    assert results[0].score >= results[-1].score


def test_retrieval_respects_top_k(retriever):
    results = retriever.retrieve("query", top_k=2)
    assert len(results) <= 2


def test_bm25_indexing():
    store = MockVectorStore([])
    encoder = MockEncoder()
    config = RetrievalConfig()
    retriever = HybridRetriever(store, encoder, config)

    corpus = ["machine learning algorithms", "deep neural networks", "data science tools"]
    retriever.index_corpus(corpus)
    assert retriever._bm25 is not None


def test_retrieved_context_has_source(retriever):
    results = retriever.retrieve("machine learning")
    for r in results:
        assert isinstance(r.source, str)
