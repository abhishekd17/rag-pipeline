"""CLI entrypoint for document ingestion."""

from __future__ import annotations

import argparse
import time

import structlog

from src.config import load_config
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import RecursiveChunker
from src.embeddings.encoder import EmbeddingEncoder
from src.vectorstore.store import VectorStore

logger = structlog.get_logger(__name__)


def run_ingestion(source: str, config_path: str = "configs/config.yaml") -> dict:
    """Run the full ingestion pipeline: load → chunk → embed → store."""
    config = load_config(config_path)

    start = time.perf_counter()
    logger.info("ingestion_started", source=source)

    # Load documents
    loader = DocumentLoader(source)
    documents = loader.load()
    logger.info("documents_loaded", count=len(documents))

    # Chunk documents
    chunker = RecursiveChunker(config.chunking)
    all_chunks = []
    for doc in documents:
        chunks = chunker.chunk_text(
            doc.content, doc_id=doc.doc_id, metadata=doc.metadata
        )
        all_chunks.extend(chunks)
    logger.info("chunks_created", count=len(all_chunks))

    # Generate embeddings
    encoder = EmbeddingEncoder(config.embeddings)
    texts = [chunk.content for chunk in all_chunks]
    embeddings = encoder.encode_batch(texts)
    logger.info("embeddings_generated", count=len(embeddings))

    # Store in vector database
    store = VectorStore(config.vectorstore)
    ids = [chunk.chunk_id for chunk in all_chunks]
    metadatas = [chunk.metadata for chunk in all_chunks]
    store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    elapsed = time.perf_counter() - start
    stats = {
        "documents": len(documents),
        "chunks": len(all_chunks),
        "embeddings": len(embeddings),
        "elapsed_seconds": round(elapsed, 2),
    }
    logger.info("ingestion_complete", **stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG pipeline")
    parser.add_argument("--source", required=True, help="Path to document file or directory")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file path")
    args = parser.parse_args()

    run_ingestion(args.source, args.config)


if __name__ == "__main__":
    main()
