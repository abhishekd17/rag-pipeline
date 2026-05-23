"""Multi-format document loader supporting PDF, TXT, Markdown, and JSON."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import structlog

logger = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".json"}


@dataclass
class Document:
    content: str
    metadata: dict[str, str | int | float] = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            self.doc_id = hashlib.sha256(self.content.encode()).hexdigest()[:16]


class DocumentLoader:
    """Load documents from a directory or single file path."""

    def __init__(self, source: str | Path) -> None:
        self.source = Path(source)

    def load(self) -> list[Document]:
        """Load all documents from the source path."""
        documents: list[Document] = []

        if self.source.is_file():
            doc = self._load_file(self.source)
            if doc:
                documents.append(doc)
        elif self.source.is_dir():
            for doc in self._load_directory(self.source):
                documents.append(doc)
        else:
            raise FileNotFoundError(f"Source path not found: {self.source}")

        logger.info("documents_loaded", count=len(documents), source=str(self.source))
        return documents

    def _load_directory(self, directory: Path) -> Iterator[Document]:
        """Recursively load documents from a directory."""
        for filepath in sorted(directory.rglob("*")):
            if filepath.suffix.lower() in SUPPORTED_EXTENSIONS:
                doc = self._load_file(filepath)
                if doc:
                    yield doc

    def _load_file(self, filepath: Path) -> Document | None:
        """Load a single file based on its extension."""
        ext = filepath.suffix.lower()
        metadata = {
            "source": str(filepath),
            "filename": filepath.name,
            "extension": ext,
        }

        try:
            if ext == ".pdf":
                content = self._load_pdf(filepath)
            elif ext == ".json":
                content = self._load_json(filepath)
            else:
                content = filepath.read_text(encoding="utf-8")

            if not content.strip():
                logger.warning("empty_document", path=str(filepath))
                return None

            metadata["char_count"] = len(content)
            return Document(content=content, metadata=metadata)

        except Exception as e:
            logger.error("load_failed", path=str(filepath), error=str(e))
            return None

    def _load_pdf(self, filepath: Path) -> str:
        """Extract text from a PDF file."""
        from pypdf import PdfReader

        reader = PdfReader(str(filepath))
        pages: list[str] = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
        return "\n\n".join(pages)

    def _load_json(self, filepath: Path) -> str:
        """Load JSON and extract text content."""
        data = json.loads(filepath.read_text(encoding="utf-8"))

        if isinstance(data, str):
            return data
        if isinstance(data, dict):
            if "content" in data:
                return str(data["content"])
            if "text" in data:
                return str(data["text"])
            return json.dumps(data, indent=2)
        if isinstance(data, list):
            parts = []
            for item in data:
                if isinstance(item, dict) and "content" in item:
                    parts.append(str(item["content"]))
                elif isinstance(item, str):
                    parts.append(item)
                else:
                    parts.append(json.dumps(item))
            return "\n\n".join(parts)

        return str(data)
