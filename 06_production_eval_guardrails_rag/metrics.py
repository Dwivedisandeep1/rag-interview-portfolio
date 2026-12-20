"""Retrieval and RAGAS-style generation evaluation metrics implemented from scratch.

Covers the complete metric triad interviewers expect:
1. Retrieval: Hit@K, Recall@K, Precision@K, MRR@K, NDCG@K
2. Context Quality: Context Precision, Context Recall
3. Generation Quality: Faithfulness, Answer Relevance, Citation Accuracy
"""

from __future__ import annotations

import math
import re
from typing import Sequence

from shared.math_utils import cosine_similarity, split_sentences, tokenize
from shared.providers import BaseEmbedder, HashDenseEmbedder
from shared.schemas import Chunk


def _dedupe_doc_ids(doc_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def hit_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    top = set(_dedupe_doc_ids(retrieved_doc_ids)[:k])
    return 1.0 if (top & rel) else 0.0


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    top = set(_dedupe_doc_ids(retrieved_doc_ids)[:k])
    return len(top & rel) / len(rel)


def precision_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    rel = set(relevant_doc_ids)
    top = _dedupe_doc_ids(retrieved_doc_ids)[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in rel) / len(top)


def mrr_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    rel = set(relevant_doc_ids)
    for rank, doc_id in enumerate(_dedupe_doc_ids(retrieved_doc_ids)[:k], start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    top = _dedupe_doc_ids(retrieved_doc_ids)[:k]
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, d in enumerate(top, start=1) if d in rel)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision_score(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str]) -> float:
    """RAGAS-style average precision rewarding relevant chunks ranked near the top."""
    rel = set(relevant_doc_ids)
    unique = _dedupe_doc_ids(retrieved_doc_ids)
    if not unique or not rel:
        return 0.0
    precisions: list[float] = []
    hits = 0
    for rank, doc_id in enumerate(unique, start=1):
        if doc_id in rel:
            hits += 1
            precisions.append(hits / rank)
    return sum(precisions) / len(precisions) if precisions else 0.0


def context_recall_score(retrieved_chunks: Sequence[Chunk], reference_answer: str) -> float:
    """Fraction of reference-answer factual tokens present inside retrieved contexts."""
    ref_tokens = set(tokenize(reference_answer, remove_stopwords=True))
    if not ref_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for chunk in retrieved_chunks:
        ctx_tokens.update(tokenize(f"{chunk.title} {chunk.text}", remove_stopwords=True))
    return len(ref_tokens & ctx_tokens) / len(ref_tokens)


def faithfulness_score(answer: str, retrieved_chunks: Sequence[Chunk], claim_threshold: float = 0.50) -> float:
    """Fraction of claims in the answer grounded in the retrieved context."""
    if not answer or answer.startswith("INSUFFICIENT_CONTEXT"):
        return 1.0
    ctx_tokens: set[str] = set()
    for chunk in retrieved_chunks:
        ctx_tokens.update(tokenize(f"{chunk.title} {chunk.text}", remove_stopwords=True))
    cleaned = re.sub(r"\[[^\]]+?:[^\]]+?\]", "", answer)
    claims = split_sentences(cleaned)
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        tokens = set(tokenize(claim, remove_stopwords=True))
        if not tokens:
            continue
        if (len(tokens & ctx_tokens) / len(tokens)) >= claim_threshold:
            supported += 1
    return supported / len(claims)


def answer_relevance_score(
    query: str,
    answer: str,
    embedder: BaseEmbedder | None = None,
) -> float:
    """Cosine similarity between the user query and generated answer."""
    if not answer or answer.startswith("INSUFFICIENT_CONTEXT"):
        return 0.0
    emb = embedder or HashDenseEmbedder()
    cleaned = re.sub(r"\[[^\]]+?:[^\]]+?\]", "", answer)
    vecs = emb.embed_texts([query, cleaned])
    return max(0.0, cosine_similarity(vecs[0], vecs[1]))


def citation_accuracy_score(answer: str, retrieved_chunks: Sequence[Chunk]) -> float:
    """Fraction of inline [doc_id:chunk_id] citations pointing to actually retrieved chunks."""
    cited = re.findall(r"\[([A-Za-z0-9\-_]+:[A-Za-z0-9\-_]+)\]", answer)
    if not cited:
        return 0.0 if not answer.startswith("INSUFFICIENT_CONTEXT") else 1.0
    valid = {f"{c.doc_id}:{c.chunk_id}" for c in retrieved_chunks}
    return sum(1 for tag in cited if tag in valid) / len(cited)
