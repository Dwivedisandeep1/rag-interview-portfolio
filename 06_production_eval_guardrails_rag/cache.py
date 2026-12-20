"""Exact + Semantic TTL cache with LRU eviction and latency/cost telemetry."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass

from shared.math_utils import cosine_similarity
from shared.providers import BaseEmbedder, HashDenseEmbedder
from shared.schemas import GenerationResult


@dataclass
class CacheEntry:
    """Cached response paired with normalized embedding and expiry timestamp."""

    query: str
    embedding: list[float]
    result: GenerationResult
    expires_at: float


class SemanticTTLCache:
    """Two-tier cache reducing LLM API cost and p95 latency on repeated/paraphrased queries."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        *,
        similarity_threshold: float = 0.88,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
        est_cost_per_call_usd: float = 0.002,
    ) -> None:
        self.embedder = embedder or HashDenseEmbedder()
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.est_cost_per_call_usd = est_cost_per_call_usd
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()

        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    @staticmethod
    def _key(query: str) -> str:
        norm = " ".join(query.lower().strip().split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._store.items() if v.expires_at <= now]
        for k in expired:
            del self._store[k]

    def get(self, query: str) -> tuple[GenerationResult | None, str]:
        now = time.time()
        self._evict_expired(now)

        key = self._key(query)
        if key in self._store:
            self._store.move_to_end(key)
            self.exact_hits += 1
            return self._store[key].result, "exact_hit"

        q_vec = self.embedder.embed_query(query)
        best_key: str | None = None
        best_sim = -1.0
        for candidate_key, entry in self._store.items():
            sim = cosine_similarity(q_vec, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_key = candidate_key

        if best_key is not None and best_sim >= self.similarity_threshold:
            self._store.move_to_end(best_key)
            self.semantic_hits += 1
            return self._store[best_key].result, f"semantic_hit({best_sim:.3f})"

        self.misses += 1
        return None, "miss"

    def put(self, query: str, result: GenerationResult) -> None:
        now = time.time()
        self._evict_expired(now)
        key = self._key(query)
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self.max_entries:
            self._store.popitem(last=False)

        self._store[key] = CacheEntry(
            query=query,
            embedding=self.embedder.embed_query(query),
            result=result,
            expires_at=now + self.ttl_seconds,
        )

    def stats(self) -> dict[str, float | int]:
        total_hits = self.exact_hits + self.semantic_hits
        total = total_hits + self.misses
        return {
            "entries": len(self._store),
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate": round(total_hits / total, 3) if total else 0.0,
            "estimated_cost_saved_usd": round(total_hits * self.est_cost_per_call_usd, 4),
        }
