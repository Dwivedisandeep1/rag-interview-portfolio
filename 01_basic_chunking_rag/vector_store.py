"""Minimal exact vector store with cosine/dot/L2 metrics and JSON persistence.

Production swap-in: replace `_score` + linear scan with FAISS IndexFlatIP/HNSW,
Qdrant, pgvector, or Pinecone while keeping the exact same `add`/`search` API.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from shared.math_utils import cosine_similarity, dot_product, l2_distance
from shared.providers import BaseEmbedder
from shared.schemas import Chunk, RetrievalResult

Metric = Literal["cosine", "dot", "l2"]
MetadataFilter = Callable[[dict[str, Any]], bool]


class ExactVectorStore:
    """In-memory flat vector index supporting exact similarity search."""

    def __init__(self, embedder: BaseEmbedder, metric: Metric = "cosine") -> None:
        self.embedder = embedder
        self.metric = metric
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: Sequence[Chunk]) -> None:
        """Embed and index a batch of chunks."""
        if not chunks:
            return
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        self._chunks.extend(chunks)
        self._vectors.extend(vectors)

    def _score(self, query_vec: Sequence[float], doc_vec: Sequence[float]) -> float:
        if self.metric == "cosine":
            return cosine_similarity(query_vec, doc_vec)
        if self.metric == "dot":
            return dot_product(query_vec, doc_vec)
        if self.metric == "l2":
            # Convert distance to monotonically increasing similarity score
            return 1.0 / (1.0 + l2_distance(query_vec, doc_vec))
        raise ValueError(f"Unsupported metric: {self.metric}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievalResult]:
        """Return top_k chunks matching the query (with optional pre-filtering)."""
        if not self._chunks or top_k <= 0:
            return []
        query_vec = self.embedder.embed_query(query)
        scored: list[tuple[float, Chunk]] = []
        for chunk, vec in zip(self._chunks, self._vectors):
            if metadata_filter is not None and not metadata_filter(chunk.metadata):
                continue
            scored.append((self._score(query_vec, vec), chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievalResult] = []
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    retriever=f"dense_{self.metric}",
                    rank=rank,
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        """Persist chunks and embeddings to JSON for local reload."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metric": self.metric,
            "dimension": self.embedder.dimension,
            "chunks": [asdict(c) for c in self._chunks],
            "vectors": self._vectors,
        }
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, embedder: BaseEmbedder) -> "ExactVectorStore":
        """Reload a persisted index."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(embedder=embedder, metric=data["metric"])
        store._chunks = [Chunk(**raw) for raw in data["chunks"]]
        store._vectors = data["vectors"]
        return store
