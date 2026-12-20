"""Rank and score fusion algorithms for hybrid retrieval."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from shared.math_utils import min_max_normalize
from shared.schemas import Chunk, RetrievalResult


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievalResult]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    top_k: int = 10,
) -> list[RetrievalResult]:
    """Merge heterogeneous ranked lists using Reciprocal Rank Fusion (RRF).

    score(d) = sum_{r in lists} weight_r * (1 / (k + rank_r(d)))

    Avoids unstable calibration between unbounded BM25 scores and [-1, 1] cosines.
    """
    fused_scores: dict[str, float] = defaultdict(float)
    chunk_lookup: dict[str, Chunk] = {}
    provenance: dict[str, dict[str, int]] = defaultdict(dict)

    for source_name, results in ranked_lists.items():
        weight = (weights or {}).get(source_name, 1.0)
        for fallback_rank, res in enumerate(results, start=1):
            key = f"{res.chunk.doc_id}:{res.chunk.chunk_id}"
            rank = res.rank if res.rank > 0 else fallback_rank
            fused_scores[key] += weight * (1.0 / (k + rank))
            chunk_lookup[key] = res.chunk
            provenance[key][f"{source_name}_rank"] = rank

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    merged: list[RetrievalResult] = []
    for final_rank, (key, score) in enumerate(ordered, start=1):
        merged.append(
            RetrievalResult(
                chunk=chunk_lookup[key],
                score=score,
                retriever="rrf_hybrid",
                rank=final_rank,
                metadata=provenance[key],
            )
        )
    return merged


def weighted_score_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievalResult]],
    *,
    weights: Mapping[str, float] | None = None,
    top_k: int = 10,
) -> list[RetrievalResult]:
    """Linear combination after per-list min-max normalization (alpha tuning alternative)."""
    fused_scores: dict[str, float] = defaultdict(float)
    chunk_lookup: dict[str, Chunk] = {}

    for source_name, results in ranked_lists.items():
        if not results:
            continue
        weight = (weights or {}).get(source_name, 1.0)
        norm_scores = min_max_normalize([r.score for r in results])
        for res, norm in zip(results, norm_scores):
            key = f"{res.chunk.doc_id}:{res.chunk.chunk_id}"
            fused_scores[key] += weight * norm
            chunk_lookup[key] = res.chunk

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        RetrievalResult(
            chunk=chunk_lookup[key],
            score=score,
            retriever="weighted_hybrid",
            rank=idx,
        )
        for idx, (key, score) in enumerate(ordered, start=1)
    ]
