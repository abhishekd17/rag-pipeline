"""Text chunking strategies for document splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

import structlog

from src.config import ChunkingConfig

logger = structlog.get_logger(__name__)


@dataclass
class TextChunk:
    content: str
    chunk_id: str = ""
    doc_id: str = ""
    chunk_index: int = 0
    metadata: dict[str, str | int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id:
            raw = f"{self.doc_id}:{self.chunk_index}:{self.content[:100]}"
            self.chunk_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


class RecursiveChunker:
    """Recursive character text splitter with configurable overlap."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        config = config or ChunkingConfig()
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self.separators = config.separators

    def chunk_text(self, text: str, doc_id: str = "", metadata: dict | None = None) -> list[TextChunk]:
        """Split text into overlapping chunks using recursive separators."""
        splits = self._recursive_split(text, self.separators)
        chunks = self._merge_splits(splits, doc_id, metadata or {})
        logger.debug("text_chunked", doc_id=doc_id, num_chunks=len(chunks))
        return chunks

    def _recursive_split(self, text: str, separators: Sequence[str]) -> list[str]:
        """Recursively split text by trying separators in order."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        separator = separators[0] if separators else ""
        remaining_separators = separators[1:] if len(separators) > 1 else []

        if separator:
            parts = text.split(separator)
        else:
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        results: list[str] = []
        for part in parts:
            if len(part) <= self.chunk_size:
                if part.strip():
                    results.append(part)
            elif remaining_separators:
                results.extend(self._recursive_split(part, remaining_separators))
            else:
                for i in range(0, len(part), self.chunk_size):
                    segment = part[i:i + self.chunk_size]
                    if segment.strip():
                        results.append(segment)

        return results

    def _merge_splits(
        self, splits: list[str], doc_id: str, metadata: dict
    ) -> list[TextChunk]:
        """Merge small splits into chunks respecting size and overlap constraints."""
        chunks: list[TextChunk] = []
        current_parts: list[str] = []
        current_length = 0

        for split in splits:
            split_len = len(split)

            if current_length + split_len > self.chunk_size and current_parts:
                chunk_text = " ".join(current_parts)
                chunks.append(
                    TextChunk(
                        content=chunk_text,
                        doc_id=doc_id,
                        chunk_index=len(chunks),
                        metadata={**metadata, "char_count": len(chunk_text)},
                    )
                )
                # Keep overlap by retaining trailing parts
                overlap_parts: list[str] = []
                overlap_len = 0
                for part in reversed(current_parts):
                    if overlap_len + len(part) > self.chunk_overlap:
                        break
                    overlap_parts.insert(0, part)
                    overlap_len += len(part)
                current_parts = overlap_parts
                current_length = overlap_len

            current_parts.append(split)
            current_length += split_len

        if current_parts:
            chunk_text = " ".join(current_parts)
            chunks.append(
                TextChunk(
                    content=chunk_text,
                    doc_id=doc_id,
                    chunk_index=len(chunks),
                    metadata={**metadata, "char_count": len(chunk_text)},
                )
            )

        return chunks
