"""Demo: Ablation study — Dense vs BM25 vs RRF Hybrid vs Hybrid + Rerank."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.sample_corpus import SAMPLE_DOCUMENTS, SAMPLE_EVAL_CASES

p02 = importlib.import_module("02_hybrid_search_reranking_rag")
HybridRerankRAG = p02.HybridRerankRAG


def mrr_at_k(retrieved_doc_ids: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def main() -> None:
    rag = HybridRerankRAG()
    n_chunks = rag.index(SAMPLE_DOCUMENTS)

    print("=" * 72)
    print(f"PROJECT 02: HYBRID SEARCH + RRF + RERANKING ABLATION ({n_chunks} chunks)")
    print("=" * 72)
    print(f"{'Mode':<16} | {'Hit@3':>8} | {'MRR@3':>8} | {'Exact-ID MRR':>12}")
    print("-" * 54)

    for mode in ("dense_only", "bm25_only", "rrf_hybrid", "hybrid_rerank"):
        hits = 0
        mrr_scores: list[float] = []
        id_mrr_scores: list[float] = []
        for case in SAMPLE_EVAL_CASES:
            res, _ = rag.retrieve(case["query"], mode=mode, top_k=3)
            doc_ids = [r.chunk.doc_id for r in res]
            rel = set(case["relevant_doc_ids"])
            if rel & set(doc_ids):
                hits += 1
            score = mrr_at_k(doc_ids, rel)
            mrr_scores.append(score)
            if "exact_id" in case["category"]:
                id_mrr_scores.append(score)
        hit_rate = hits / len(SAMPLE_EVAL_CASES)
        avg_mrr = sum(mrr_scores) / len(mrr_scores)
        avg_id_mrr = sum(id_mrr_scores) / len(id_mrr_scores)
        print(f"{mode:<16} | {hit_rate:>7.1%} | {avg_mrr:>8.3f} | {avg_id_mrr:>12.3f}")

    print("\n--- Inspecting Two-Stage Reranking Trace ---")
    gen = rag.ask("What caused ERR-5103 timeouts during the November 2025 outage?", mode="hybrid_rerank", top_k=2)
    print(f"Answer: {gen.answer}")
    for step in gen.trace:
        print(f"  [{step.stage}] {step.action} ({step.latency_ms:.2f} ms) {step.details}")


if __name__ == "__main__":
    main()
