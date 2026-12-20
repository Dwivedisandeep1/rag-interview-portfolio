"""Two-stage Hybrid Retrieval + RRF + Cross-Encoder Reranking RAG pipeline."""

from __future__ import annotations

import importlib
import time
from typing import Literal, Sequence

from shared.providers import (
    BaseEmbedder,
    BaseLLM,
    BaseReranker,
    ExtractiveGroundedLLM,
    FeatureCrossEncoderReranker,
    HashDenseEmbedder,
)
from shared.schemas import Chunk, Citation, Document, GenerationResult, RetrievalResult, TraceStep

from .bm25 import BM25Okapi
from .fusion import reciprocal_rank_fusion

_p01 = importlib.import_module("01_basic_chunking_rag")
RecursiveCharacterChunker = _p01.RecursiveCharacterChunker
ExactVectorStore = _p01.ExactVectorStore

RetrievalMode = Literal["dense_only", "bm25_only", "rrf_hybrid", "hybrid_rerank"]


class HybridRerankRAG:
    """Production retrieval stack supporting controlled ablation across 4 modes."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        llm: BaseLLM | None = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.embedder = embedder or HashDenseEmbedder()
        self.reranker = reranker or FeatureCrossEncoderReranker(embedder=self.embedder)
        self.llm = llm or ExtractiveGroundedLLM()
        self.chunker = RecursiveCharacterChunker(chunk_size=320, overlap_sentences=1)
        self.dense_store = ExactVectorStore(embedder=self.embedder, metric="cosine")
        self.bm25 = BM25Okapi()
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self._chunks: list[Chunk] = []

    def index(self, documents: Sequence[Document]) -> int:
        self._chunks = self.chunker.chunk_many(documents)
        self.dense_store.add(self._chunks)
        self.bm25.fit(self._chunks)
        return len(self._chunks)

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 12,
    ) -> tuple[list[RetrievalResult], list[TraceStep]]:
        trace: list[TraceStep] = []

        if mode == "dense_only":
            t0 = time.perf_counter()
            hits = self.dense_store.search(query, top_k=top_k)
            trace.append(TraceStep("retrieve", "dense_only", (time.perf_counter() - t0) * 1000))
            return hits, trace

        if mode == "bm25_only":
            t0 = time.perf_counter()
            hits = self.bm25.search(query, top_k=top_k)
            trace.append(TraceStep("retrieve", "bm25_only", (time.perf_counter() - t0) * 1000))
            return hits, trace

        # Stage 1: Recall-oriented parallel candidate generation
        t0 = time.perf_counter()
        dense_hits = self.dense_store.search(query, top_k=candidate_k)
        bm25_hits = self.bm25.search(query, top_k=candidate_k)
        fused = reciprocal_rank_fusion(
            {"dense": dense_hits, "bm25": bm25_hits},
            k=self.rrf_k,
            weights={"dense": self.dense_weight, "bm25": self.bm25_weight},
            top_k=candidate_k if mode == "hybrid_rerank" else top_k,
        )
        trace.append(
            TraceStep(
                stage="retrieve_and_fuse",
                action=f"rrf(k={self.rrf_k}, candidate_k={candidate_k})",
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={"dense_hits": len(dense_hits), "bm25_hits": len(bm25_hits), "fused": len(fused)},
            )
        )

        if mode == "rrf_hybrid":
            return fused[:top_k], trace

        # Stage 2: Precision-oriented cross-encoder reranking
        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query, fused, top_k=top_k)
        trace.append(
            TraceStep(
                stage="rerank",
                action="cross_encoder_rerank",
                latency_ms=(time.perf_counter() - t1) * 1000,
                details={"in_candidates": len(fused), "out_top_k": len(reranked)},
            )
        )
        return reranked, trace

    def ask(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 3,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        results, trace = self.retrieve(query, mode=mode, top_k=top_k)
        if not results:
            return GenerationResult(
                query=query,
                answer="INSUFFICIENT_CONTEXT: No relevant documents found.",
                abstained=True,
                trace=trace,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        t_gen = time.perf_counter()
        answer = self.llm.generate(
            "Answer strictly using cited chunks.",
            query,
            contexts=[r.chunk for r in results],
            query=query,
        )
        trace.append(TraceStep("generate", "grounded_synthesis", (time.perf_counter() - t_gen) * 1000))
        abstained = answer.startswith("INSUFFICIENT_CONTEXT")
        citations = [
            Citation(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.title,
                excerpt=r.chunk.text,
                score=r.score,
            )
            for r in results
        ]
        return GenerationResult(
            query=query,
            answer=answer,
            citations=[] if abstained else citations,
            retrieved=results,
            abstained=abstained,
            trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
            metadata={"mode": mode},
        )
