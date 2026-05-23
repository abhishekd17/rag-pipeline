"""FastAPI server exposing the RAG pipeline as a REST API."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import structlog

from src.config import load_config
from src.pipeline import RAGPipeline

logger = structlog.get_logger(__name__)

pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    config = load_config()
    pipeline = RAGPipeline(config)
    logger.info("pipeline_initialized")
    yield
    logger.info("pipeline_shutdown")


app = FastAPI(
    title="RAG Pipeline API",
    description="Production-grade Retrieval-Augmented Generation service",
    version="1.0.0",
    lifespan=lifespan,
)

config = load_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The question to answer")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of contexts to retrieve")


class ContextItem(BaseModel):
    content: str
    score: float
    source: str = ""


class QueryResponse(BaseModel):
    answer: str
    contexts: list[ContextItem]
    model: str
    latency_ms: float
    token_usage: dict[str, int] = {}


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    documents_indexed: int


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with system status."""
    doc_count = pipeline.document_count if pipeline else 0
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        documents_indexed=doc_count,
    )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the RAG pipeline with a natural language question."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    start = time.perf_counter()

    try:
        result = pipeline.query(request.query, top_k=request.top_k)
    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Query processing failed")

    latency_ms = (time.perf_counter() - start) * 1000

    contexts = [
        ContextItem(content=ctx.content, score=ctx.score, source=ctx.source)
        for ctx in result.contexts
    ]

    return QueryResponse(
        answer=result.answer,
        contexts=contexts,
        model=result.model,
        latency_ms=round(latency_ms, 2),
        token_usage=result.token_usage,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """Ingest a single document into the pipeline."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    content = await file.read()
    text = content.decode("utf-8")

    try:
        stats = pipeline.ingest_text(text, metadata={"filename": file.filename})
    except Exception as e:
        logger.error("ingest_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Ingestion failed")

    return IngestResponse(
        documents=1,
        chunks=stats["chunks"],
        message=f"Successfully ingested '{file.filename}' into {stats['chunks']} chunks",
    )


@app.delete("/documents")
async def clear_documents():
    """Clear all indexed documents."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    pipeline.reset()
    return {"message": "All documents cleared", "status": "success"}
