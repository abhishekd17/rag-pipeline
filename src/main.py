"""CLI interface for the RAG pipeline."""

from __future__ import annotations

import argparse
import sys

import structlog

from src.config import load_config
from src.pipeline import RAGPipeline
from src.ingestion.loader import DocumentLoader

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger(__name__)


def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest documents from a source path."""
    config = load_config(args.config)
    pipeline = RAGPipeline(config)

    loader = DocumentLoader(args.source)
    documents = loader.load()

    if not documents:
        print("No documents found to ingest.")
        sys.exit(1)

    stats = pipeline.ingest_documents(documents)
    print(f"\nIngestion complete:")
    print(f"  Documents: {stats['documents']}")
    print(f"  Chunks: {stats['chunks']}")
    print(f"  Total indexed: {pipeline.document_count}")


def cmd_query(args: argparse.Namespace) -> None:
    """Query the pipeline."""
    config = load_config(args.config)
    pipeline = RAGPipeline(config)

    if pipeline.document_count == 0:
        print("No documents indexed. Run 'ingest' first.")
        sys.exit(1)

    result = pipeline.query(args.question, top_k=args.top_k)

    print(f"\nAnswer ({result.model}, {result.latency_ms:.0f}ms):")
    print(f"{'─' * 60}")
    print(result.answer)
    print(f"\n{'─' * 60}")
    print(f"Sources ({len(result.contexts)} contexts used):")
    for i, ctx in enumerate(result.contexts, 1):
        source = ctx.source or "unknown"
        print(f"  [{i}] score={ctx.score:.4f} | {source}")
        print(f"      {ctx.content[:120]}...")


def cmd_serve(args: argparse.Namespace) -> None:
    """Launch the API server."""
    import uvicorn

    config = load_config(args.config)
    uvicorn.run(
        "src.api.server:app",
        host=config.api.host,
        port=config.api.port,
        reload=args.reload,
    )


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="RAG Pipeline — Production-grade Retrieval-Augmented Generation",
    )
    parser.add_argument("--config", default="configs/config.yaml", help="Config file path")
    subparsers = parser.add_subparsers(dest="command")

    # Ingest
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("source", help="Path to file or directory")

    # Query
    query_parser = subparsers.add_parser("query", help="Query the pipeline")
    query_parser.add_argument("question", help="Question to ask")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of contexts")

    # Serve
    serve_parser = subparsers.add_parser("serve", help="Launch API server")
    serve_parser.add_argument("--reload", action="store_true", help="Enable hot reload")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    cli()
