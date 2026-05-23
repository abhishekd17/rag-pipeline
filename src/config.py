"""Configuration loader for the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EmbeddingConfig:
    provider: str = "sentence-transformers"
    model: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 64
    normalize: bool = True


@dataclass
class ChunkingConfig:
    strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 50
    separators: list[str] = field(default_factory=lambda: ["\n\n", "\n", ". ", " "])


@dataclass
class VectorStoreConfig:
    backend: str = "chromadb"
    persist_directory: str = "./data/vectorstore"
    collection_name: str = "documents"
    distance_metric: str = "cosine"


@dataclass
class HybridConfig:
    enabled: bool = True
    alpha: float = 0.7
    sparse_method: str = "bm25"


@dataclass
class RetrievalConfig:
    top_k: int = 10
    final_k: int = 5
    rerank: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hybrid: HybridConfig = field(default_factory=HybridConfig)


@dataclass
class GenerationConfig:
    provider: str = "openai"
    model: str = "gpt-4"
    temperature: float = 0.1
    max_tokens: int = 1024
    system_prompt: str = (
        "You are a helpful research assistant. Answer based ONLY on the provided context."
    )


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:3000"])


@dataclass
class PipelineConfig:
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    api: APIConfig = field(default_factory=APIConfig)


def _build_nested(cls: type, data: dict[str, Any]) -> Any:
    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key in field_types and isinstance(value, dict):
            nested_cls = eval(field_types[key])  # noqa: S307
            kwargs[key] = _build_nested(nested_cls, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path = "configs/config.yaml") -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        return PipelineConfig()

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    return _build_nested(PipelineConfig, raw)
