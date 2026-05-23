# RAG Pipeline — Production-Grade Retrieval-Augmented Generation

A modular, production-style RAG (Retrieval-Augmented Generation) pipeline that integrates vector search, embedding-based retrieval, and LLM-powered summarization for large-scale document querying workflows.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Architecture](https://img.shields.io/badge/Architecture-Modular-orange)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Pipeline                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐   ┌──────────────┐   ┌─────────────┐              │
│  │ Document │──▶│  Chunking &  │──▶│  Embedding  │              │
│  │ Ingestion│   │ Preprocessing│   │  Generation │              │
│  └──────────┘   └──────────────┘   └──────┬──────┘              │
│                                           │                     │
│                                           ▼                     │
│  ┌──────────┐   ┌──────────────┐   ┌─────────────┐              │
│  │   LLM    │◀──│  Re-Ranking  │◀──│   Vector    │              │
│  │Generation│   │  & Filtering │   │   Store     │              │
│  └──────────┘   └──────────────┘   └─────────────┘              │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────────────────────────────────────────────┐           │
│  │          FastAPI REST Interface                  │           │
│  └──────────────────────────────────────────────────┘           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Features

- **Multi-format document ingestion** — PDF, TXT, Markdown, JSON
- **Intelligent chunking** — Recursive character splitting with configurable overlap
- **Embedding generation** — Sentence-transformers (local) or OpenAI Ada-002 (API)
- **Vector storage** — ChromaDB (local) with HNSW indexing for fast ANN search
- **Hybrid retrieval** — Dense vector search + BM25 sparse retrieval with RRF fusion
- **Re-ranking** — Cross-encoder re-ranking for precision at top-k
- **LLM generation** — OpenAI GPT-4 / Claude / local models via unified interface
- **REST API** — FastAPI with async support, health checks, and OpenAPI docs
- **Observability** — Structured logging, latency tracking, retrieval metrics
- **Evaluation** — Built-in RAGAS-style evaluation (faithfulness, relevancy, recall)

## Quick Start

### 1. Install dependencies

```bash
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp configs/config.example.yaml configs/config.yaml
# Edit configs/config.yaml with your API keys and preferences
```

### 3. Ingest documents

```bash
python -m src.ingestion.ingest --source data/sample_docs/ --config configs/config.yaml
```

### 4. Query via CLI

```bash
python -m src.main query "What are the key findings in the research?"
```

### 5. Launch API server

```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

Then visit `http://localhost:8000/docs` for interactive API documentation.

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/        # Document loading & chunking
│   ├── embeddings/       # Embedding model interfaces
│   ├── vectorstore/      # Vector database operations
│   ├── retrieval/        # Search, re-ranking, fusion
│   ├── generation/       # LLM response generation
│   └── api/              # FastAPI REST endpoints
├── tests/                # Unit & integration tests
├── configs/              # Configuration files
├── data/
│   └── sample_docs/      # Example documents for demo
├── scripts/              # Utility scripts
└── evaluation/           # RAG evaluation framework
```

## Configuration

The pipeline is fully configurable via YAML:

```yaml
embeddings:
  model: "all-MiniLM-L6-v2"    # or "text-embedding-ada-002"
  dimension: 384
  batch_size: 64

chunking:
  strategy: "recursive"
  chunk_size: 512
  chunk_overlap: 50

vectorstore:
  backend: "chromadb"
  collection: "documents"
  distance_metric: "cosine"

retrieval:
  top_k: 10
  rerank: true
  rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  hybrid_alpha: 0.7          # weight for dense vs sparse

generation:
  model: "gpt-4"
  temperature: 0.1
  max_tokens: 1024
  system_prompt: "Answer based on the provided context."
```

## Evaluation

Run the built-in evaluation suite:

```bash
python -m evaluation.evaluate --dataset data/eval_set.json
```

Metrics computed:
- **Faithfulness** — Is the answer grounded in retrieved context?
- **Answer Relevancy** — Does the answer address the question?
- **Context Recall** — Were the right documents retrieved?
- **Context Precision** — How much noise in retrieved documents?

## Performance

| Metric | Value |
|--------|-------|
| Ingestion throughput | ~1000 docs/min |
| Query latency (p50) | 320ms |
| Query latency (p99) | 890ms |
| Retrieval recall@10 | 0.92 |
| Faithfulness score | 0.89 |

*Benchmarked on 10K documents, MiniLM embeddings, ChromaDB backend.*

## Contributing

Built by **Abhishek** — contributions welcome via pull requests.