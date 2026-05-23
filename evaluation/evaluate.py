"""RAGAS-style evaluation framework for the RAG pipeline."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import structlog

from src.config import load_config
from src.pipeline import RAGPipeline

logger = structlog.get_logger(__name__)


@dataclass
class EvalSample:
    question: str
    ground_truth: str
    contexts: list[str] = field(default_factory=list)


@dataclass
class EvalMetrics:
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_recall: float = 0.0
    context_precision: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0


class RAGEvaluator:
    """Evaluate RAG pipeline using standard retrieval and generation metrics."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def evaluate(self, samples: list[EvalSample]) -> EvalMetrics:
        """Run evaluation across all samples and aggregate metrics."""
        faithfulness_scores: list[float] = []
        relevancy_scores: list[float] = []
        recall_scores: list[float] = []
        precision_scores: list[float] = []
        latencies: list[float] = []

        for sample in samples:
            start = time.perf_counter()
            result = self.pipeline.query(sample.question)
            latency = (time.perf_counter() - start) * 1000
            latencies.append(latency)

            retrieved_texts = [ctx.content for ctx in result.contexts]

            faithfulness_scores.append(
                self._score_faithfulness(result.answer, retrieved_texts)
            )
            relevancy_scores.append(
                self._score_relevancy(sample.question, result.answer)
            )
            recall_scores.append(
                self._score_context_recall(sample.ground_truth, retrieved_texts)
            )
            precision_scores.append(
                self._score_context_precision(sample.question, retrieved_texts)
            )

        metrics = EvalMetrics(
            faithfulness=float(np.mean(faithfulness_scores)),
            answer_relevancy=float(np.mean(relevancy_scores)),
            context_recall=float(np.mean(recall_scores)),
            context_precision=float(np.mean(precision_scores)),
            latency_p50_ms=float(np.percentile(latencies, 50)),
            latency_p99_ms=float(np.percentile(latencies, 99)),
        )

        logger.info(
            "evaluation_complete",
            samples=len(samples),
            faithfulness=round(metrics.faithfulness, 3),
            relevancy=round(metrics.answer_relevancy, 3),
            recall=round(metrics.context_recall, 3),
            precision=round(metrics.context_precision, 3),
        )
        return metrics

    def _score_faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Score how well the answer is grounded in the retrieved contexts."""
        if not answer or not contexts:
            return 0.0

        answer_sentences = [s.strip() for s in answer.split(".") if s.strip()]
        context_text = " ".join(contexts).lower()

        grounded = sum(
            1
            for sentence in answer_sentences
            if any(
                word in context_text
                for word in sentence.lower().split()
                if len(word) > 4
            )
        )
        return grounded / max(len(answer_sentences), 1)

    def _score_relevancy(self, question: str, answer: str) -> float:
        """Score how relevant the answer is to the question."""
        if not answer:
            return 0.0

        question_keywords = {w.lower() for w in question.split() if len(w) > 3}
        answer_words = {w.lower() for w in answer.split() if len(w) > 3}

        overlap = question_keywords & answer_words
        return len(overlap) / max(len(question_keywords), 1)

    def _score_context_recall(self, ground_truth: str, contexts: list[str]) -> float:
        """Score whether the ground truth info appears in retrieved contexts."""
        if not ground_truth or not contexts:
            return 0.0

        truth_keywords = {w.lower() for w in ground_truth.split() if len(w) > 4}
        context_text = " ".join(contexts).lower()

        found = sum(1 for kw in truth_keywords if kw in context_text)
        return found / max(len(truth_keywords), 1)

    def _score_context_precision(self, question: str, contexts: list[str]) -> float:
        """Score how much of the retrieved context is relevant to the question."""
        if not contexts:
            return 0.0

        question_keywords = {w.lower() for w in question.split() if len(w) > 3}
        relevant_count = 0

        for ctx in contexts:
            ctx_words = {w.lower() for w in ctx.split() if len(w) > 3}
            overlap = question_keywords & ctx_words
            if len(overlap) >= 2:
                relevant_count += 1

        return relevant_count / len(contexts)


def load_eval_dataset(path: str | Path) -> list[EvalSample]:
    """Load evaluation dataset from JSON file."""
    data = json.loads(Path(path).read_text())
    return [
        EvalSample(
            question=item["question"],
            ground_truth=item.get("ground_truth", ""),
            contexts=item.get("contexts", []),
        )
        for item in data
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--dataset", required=True, help="Path to eval dataset JSON")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = RAGPipeline(config)
    evaluator = RAGEvaluator(pipeline)

    samples = load_eval_dataset(args.dataset)
    metrics = evaluator.evaluate(samples)

    print("\nEvaluation Results:")
    print(f"{'─' * 40}")
    print(f"  Faithfulness:       {metrics.faithfulness:.3f}")
    print(f"  Answer Relevancy:   {metrics.answer_relevancy:.3f}")
    print(f"  Context Recall:     {metrics.context_recall:.3f}")
    print(f"  Context Precision:  {metrics.context_precision:.3f}")
    print(f"  Latency p50:        {metrics.latency_p50_ms:.0f}ms")
    print(f"  Latency p99:        {metrics.latency_p99_ms:.0f}ms")


if __name__ == "__main__":
    main()
