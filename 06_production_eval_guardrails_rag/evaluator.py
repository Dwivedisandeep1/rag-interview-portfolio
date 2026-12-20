"""Golden-dataset regression evaluator with CI quality gates and JSON reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from shared.providers import BaseEmbedder, HashDenseEmbedder
from shared.schemas import GenerationResult

from .metrics import (
    answer_relevance_score,
    citation_accuracy_score,
    context_precision_score,
    context_recall_score,
    faithfulness_score,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


@dataclass
class EvalReport:
    """Aggregated evaluation report for a named RAG pipeline."""

    pipeline_name: str
    num_cases: int
    k: int
    aggregates: dict[str, float]
    passed_gate: bool
    gate_failures: list[str] = field(default_factory=list)
    per_case: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class RegressionEvaluator:
    """Runs any RAG callable against a golden dataset and checks CI regression gates."""

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self.embedder = embedder or HashDenseEmbedder()

    def evaluate(
        self,
        pipeline_name: str,
        ask_fn: Callable[[str], GenerationResult],
        cases: Sequence[Mapping[str, Any]],
        *,
        k: int = 3,
        thresholds: Mapping[str, float] | None = None,
    ) -> EvalReport:
        rows: list[dict[str, Any]] = []
        totals: dict[str, float] = {
            f"hit@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"mrr@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "citation_accuracy": 0.0,
            "latency_ms": 0.0,
        }

        for case in cases:
            res = ask_fn(case["query"])
            doc_ids = [r.chunk.doc_id for r in res.retrieved]
            chunks = [r.chunk for r in res.retrieved]
            rel_ids = case["relevant_doc_ids"]

            metrics = {
                f"hit@{k}": hit_at_k(doc_ids, rel_ids, k=k),
                f"recall@{k}": recall_at_k(doc_ids, rel_ids, k=k),
                f"precision@{k}": precision_at_k(doc_ids, rel_ids, k=k),
                f"mrr@{k}": mrr_at_k(doc_ids, rel_ids, k=k),
                f"ndcg@{k}": ndcg_at_k(doc_ids, rel_ids, k=k),
                "context_precision": context_precision_score(doc_ids, rel_ids),
                "context_recall": context_recall_score(chunks, case["reference_answer"]),
                "faithfulness": faithfulness_score(res.answer, chunks),
                "answer_relevance": answer_relevance_score(case["query"], res.answer, embedder=self.embedder),
                "citation_accuracy": citation_accuracy_score(res.answer, chunks),
                "latency_ms": res.latency_ms,
            }
            for key, val in metrics.items():
                totals[key] += val
            rows.append({"id": case["id"], "query": case["query"], **metrics})

        n = max(1, len(cases))
        aggregates = {key: round(val / n, 4) for key, val in totals.items()}

        gate_failures: list[str] = []
        for metric_name, min_required in (thresholds or {}).items():
            actual = aggregates.get(metric_name, 0.0)
            if actual < min_required:
                gate_failures.append(f"{metric_name}={actual:.3f} < threshold {min_required:.3f}")

        return EvalReport(
            pipeline_name=pipeline_name,
            num_cases=len(cases),
            k=k,
            aggregates=aggregates,
            passed_gate=len(gate_failures) == 0,
            gate_failures=gate_failures,
            per_case=rows,
        )
