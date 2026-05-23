"""Tests for the vector store module."""

import pytest

from src.config import VectorStoreConfig
from src.vectorstore.store import VectorStore


@pytest.fixture
def store(tmp_path):
    config = VectorStoreConfig(
        persist_directory=str(tmp_path / "test_vs"),
        collection_name="test_collection",
    )
    return VectorStore(config)


def test_add_and_count(store):
    store.add(
        ids=["doc1", "doc2"],
        embeddings=[[0.1] * 384, [0.2] * 384],
        documents=["Hello world", "Goodbye world"],
    )
    assert store.count == 2


def test_search_returns_results(store):
    store.add(
        ids=["a", "b", "c"],
        embeddings=[[1.0] * 384, [0.5] * 384, [0.0] * 384],
        documents=["alpha document", "beta document", "gamma document"],
    )
    results = store.search(query_embedding=[1.0] * 384, top_k=2)
    assert len(results) == 2
    assert results[0].document == "alpha document"


def test_search_scores_are_valid(store):
    store.add(
        ids=["x"],
        embeddings=[[1.0] * 384],
        documents=["test doc"],
    )
    results = store.search(query_embedding=[1.0] * 384, top_k=1)
    assert results[0].score >= 0


def test_delete_documents(store):
    store.add(
        ids=["d1", "d2"],
        embeddings=[[0.1] * 384, [0.2] * 384],
        documents=["one", "two"],
    )
    assert store.count == 2
    store.delete(["d1"])
    assert store.count == 1


def test_reset_clears_all(store):
    store.add(
        ids=["r1", "r2", "r3"],
        embeddings=[[0.1] * 384, [0.2] * 384, [0.3] * 384],
        documents=["a", "b", "c"],
    )
    store.reset()
    assert store.count == 0


def test_empty_search_returns_empty(store):
    results = store.search(query_embedding=[0.5] * 384, top_k=5)
    assert results == []


def test_metadata_stored_and_retrieved(store):
    store.add(
        ids=["m1"],
        embeddings=[[0.5] * 384],
        documents=["metadata test"],
        metadatas=[{"source": "test.pdf", "page": 3}],
    )
    results = store.search(query_embedding=[0.5] * 384, top_k=1)
    assert results[0].metadata["source"] == "test.pdf"
