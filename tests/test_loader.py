"""Tests for the document loader module."""

import json
import pytest
from pathlib import Path

from src.ingestion.loader import DocumentLoader, Document


@pytest.fixture
def tmp_docs(tmp_path):
    (tmp_path / "doc1.txt").write_text("Hello world. This is document one.")
    (tmp_path / "doc2.md").write_text("# Title\n\nMarkdown content here.")
    (tmp_path / "data.json").write_text(json.dumps({"content": "JSON content field"}))
    (tmp_path / "ignored.csv").write_text("a,b,c")
    return tmp_path


def test_load_single_txt_file(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("Test content")
    loader = DocumentLoader(f)
    docs = loader.load()
    assert len(docs) == 1
    assert docs[0].content == "Test content"


def test_load_directory(tmp_docs):
    loader = DocumentLoader(tmp_docs)
    docs = loader.load()
    assert len(docs) == 3  # txt, md, json — not csv


def test_skip_unsupported_extensions(tmp_docs):
    loader = DocumentLoader(tmp_docs)
    docs = loader.load()
    extensions = [d.metadata["extension"] for d in docs]
    assert ".csv" not in extensions


def test_document_has_metadata(tmp_docs):
    loader = DocumentLoader(tmp_docs)
    docs = loader.load()
    for doc in docs:
        assert "source" in doc.metadata
        assert "filename" in doc.metadata
        assert "char_count" in doc.metadata


def test_document_id_generated(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("Unique content")
    loader = DocumentLoader(f)
    docs = loader.load()
    assert docs[0].doc_id
    assert len(docs[0].doc_id) == 16


def test_json_content_field(tmp_path):
    f = tmp_path / "data.json"
    f.write_text(json.dumps({"content": "Extracted text"}))
    loader = DocumentLoader(f)
    docs = loader.load()
    assert docs[0].content == "Extracted text"


def test_json_list(tmp_path):
    f = tmp_path / "list.json"
    data = [{"content": "Item 1"}, {"content": "Item 2"}]
    f.write_text(json.dumps(data))
    loader = DocumentLoader(f)
    docs = loader.load()
    assert "Item 1" in docs[0].content
    assert "Item 2" in docs[0].content


def test_empty_file_skipped(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("")
    loader = DocumentLoader(f)
    docs = loader.load()
    assert len(docs) == 0


def test_nonexistent_path_raises():
    loader = DocumentLoader("/nonexistent/path/doc.txt")
    with pytest.raises(FileNotFoundError):
        loader.load()
