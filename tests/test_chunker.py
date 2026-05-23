"""Tests for the text chunking module."""

import pytest

from src.config import ChunkingConfig
from src.ingestion.chunker import RecursiveChunker, TextChunk


@pytest.fixture
def chunker():
    config = ChunkingConfig(chunk_size=100, chunk_overlap=20)
    return RecursiveChunker(config)


def test_short_text_single_chunk(chunker):
    text = "This is a short text."
    chunks = chunker.chunk_text(text, doc_id="test1")
    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].doc_id == "test1"


def test_long_text_multiple_chunks(chunker):
    text = "Word " * 200
    chunks = chunker.chunk_text(text, doc_id="test2")
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.doc_id == "test2"
        assert chunk.chunk_index >= 0


def test_chunk_ids_are_unique(chunker):
    text = "Paragraph one about science.\n\nParagraph two about art.\n\nParagraph three about music."
    chunks = chunker.chunk_text(text, doc_id="test3")
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_metadata_preserved(chunker):
    text = "Some content for testing metadata."
    metadata = {"source": "test.txt", "author": "tester"}
    chunks = chunker.chunk_text(text, doc_id="test4", metadata=metadata)
    assert chunks[0].metadata["source"] == "test.txt"
    assert chunks[0].metadata["author"] == "tester"


def test_empty_text_no_chunks(chunker):
    chunks = chunker.chunk_text("", doc_id="empty")
    assert len(chunks) == 0


def test_whitespace_only_no_chunks(chunker):
    chunks = chunker.chunk_text("   \n\n   \t  ", doc_id="ws")
    assert len(chunks) == 0


def test_chunk_overlap_preserves_context():
    config = ChunkingConfig(chunk_size=50, chunk_overlap=10)
    chunker = RecursiveChunker(config)
    text = "A " * 100
    chunks = chunker.chunk_text(text, doc_id="overlap_test")
    assert len(chunks) > 1


def test_separator_hierarchy():
    config = ChunkingConfig(
        chunk_size=100,
        chunk_overlap=0,
        separators=["\n\n", "\n", " "],
    )
    chunker = RecursiveChunker(config)
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = chunker.chunk_text(text, doc_id="sep_test")
    assert any("First" in c.content for c in chunks)
    assert any("Second" in c.content for c in chunks)
