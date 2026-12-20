"""Lightweight math, tokenization, and ranking utilities (stdlib only)."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "does", "for", "from", "had", "has", "have", "how", "i", "in", "into",
        "is", "it", "its", "of", "on", "or", "our", "should", "so", "than",
        "that", "the", "their", "then", "there", "these", "they", "this",
        "to", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would", "you", "your",
    }
)

# Preserves structured codes like ERR-4029, SOC2, v2.4, Q3, SLA-99.95.
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-._][a-zA-Z0-9]+)*")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    lowercase: bool = True,
    min_len: int = 2,
) -> list[str]:
    """Tokenize text while preserving error codes, version numbers, and IDs."""
    raw = text.lower() if lowercase else text
    tokens = TOKEN_PATTERN.findall(raw)
    result: list[str] = []
    for tok in tokens:
        cleaned = tok.strip("-._")
        if len(cleaned) < min_len:
            continue
        if remove_stopwords and cleaned.lower() in STOPWORDS:
            continue
        result.append(cleaned)
    return result


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking decimal numbers."""
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    parts = SENTENCE_SPLIT_PATTERN.split(normalized)
    return [part.strip() for part in parts if part.strip()]


def dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute dot product of two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def l2_norm(vec: Sequence[float]) -> float:
    """Euclidean (L2) norm."""
    return math.sqrt(sum(v * v for v in vec))


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Return unit-length copy of a vector (zero vector stays zero)."""
    norm = l2_norm(vec)
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity in [-1.0, 1.0]. Returns 0.0 for zero vectors."""
    denom = l2_norm(vec_a) * l2_norm(vec_b)
    if denom == 0.0:
        return 0.0
    return dot_product(vec_a, vec_b) / denom


def l2_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Euclidean distance between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


def min_max_normalize(scores: Sequence[float]) -> list[float]:
    """Scale arbitrary scores to [0.0, 1.0]. Constant arrays map to 1.0 if > 0 else 0.0."""
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if math.isclose(hi, lo):
        fill = 1.0 if hi > 0 else 0.0
        return [fill for _ in scores]
    span = hi - lo
    return [(s - lo) / span for s in scores]


def rrf_score(ranks: Iterable[int], k: int = 60) -> float:
    """Reciprocal Rank Fusion score across ranked lists (1-indexed ranks)."""
    return sum(1.0 / (k + r) for r in ranks if r > 0)


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard overlap between two token sets."""
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
