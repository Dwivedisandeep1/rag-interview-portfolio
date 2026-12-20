"""Conversational RAG pipeline orchestrating rewriting, expansion, HyDE, decomposition, and self-querying."""

from __future__ import annotations

import importlib
import time
from typing import Any, Sequence

from shared.providers import BaseEmbedder, BaseLLM, ExtractiveGroundedLLM, HashDenseEmbedder
from shared.schemas import Citation, Document, GenerationResult, RetrievalResult, TraceStep

from .memory import SlidingWindowSummaryMemory
from .query_transforms import (
    HyDETransformer,
    MetadataFilterExtractor,
    MultiQueryExpander,
    QueryDecomposer,
    QueryRewriter,
    extract_entities,
)

_p01 = importlib.import_module("01_basic_chunking_rag")
_p02 = importlib.import_module("02_hybrid_search_reranking_rag")
RecursiveCharacterChunker = _p01.RecursiveCharacterChunker
ExactVectorStore = _p01.ExactVectorStore
BM25Okapi = _p02.BM25Okapi
reciprocal_rank_fusion = _p02.reciprocal_rank_fusion


class ConversationalRAG:
    """Multi-turn RAG pipeline showcasing interviewer-favorite query transforms."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        llm: BaseLLM | None = None,
        *,
        use_hyde: bool = True,
        use_multi_query: bool = True,
        use_decomposition: bool = True,
        use_metadata_filter: bool = True,
    ) -> None:
        self.embedder = embedder or HashDenseEmbedder()
        self.llm = llm or ExtractiveGroundedLLM(max_sentences=4)
        self.chunker = RecursiveCharacterChunker(chunk_size=320, overlap_sentences=1)
        self.store = ExactVectorStore(embedder=self.embedder, metric="cosine")
        self.bm25 = BM25Okapi()

        self.memory = SlidingWindowSummaryMemory(window_size=6)
        self.rewriter = QueryRewriter()
        self.expander = MultiQueryExpander(max_variants=3)
        self.hyde = HyDETransformer()
        self.decomposer = QueryDecomposer()
        self.filter_extractor = MetadataFilterExtractor()

        self.use_hyde = use_hyde
        self.use_multi_query = use_multi_query
        self.use_decomposition = use_decomposition
        self.use_metadata_filter = use_metadata_filter

    def index(self, documents: Sequence[Document]) -> int:
        chunks = self.chunker.chunk_many(documents)
        self.store.add(chunks)
        self.bm25.fit(chunks)
        return len(chunks)

    def _retrieve_with_optional_filter(
        self,
        query: str,
        filters: dict[str, Any],
        top_k: int,
    ) -> list[RetrievalResult]:
        meta_fn = (
            (lambda md: self.filter_extractor.matches(md, filters))
            if filters
            else None
        )
        hits = self.store.search(query, top_k=top_k, metadata_filter=meta_fn)
        # Safe fallback if overly strict filter yields zero results
        if not hits and meta_fn is not None:
            hits = self.store.search(query, top_k=top_k)
        return hits

    def chat(self, user_query: str, top_k: int = 4) -> GenerationResult:
        t0 = time.perf_counter()
        trace: list[TraceStep] = []

        # 1. Contextual query rewriting (coreference resolution)
        t_rw = time.perf_counter()
        standalone = self.rewriter.rewrite(user_query, self.memory)
        trace.append(
            TraceStep(
                stage="rewrite",
                action="coreference_resolution",
                latency_ms=(time.perf_counter() - t_rw) * 1000,
                details={"original": user_query, "standalone": standalone},
            )
        )

        # 2. Self-querying metadata filter extraction
        filters: dict[str, Any] = {}
        if self.use_metadata_filter:
            filters = self.filter_extractor.extract(standalone)
            if filters:
                trace.append(
                    TraceStep(
                        stage="self_query",
                        action="extract_metadata_filters",
                        latency_ms=0.05,
                        details={"filters": filters},
                    )
                )

        # 3. Decomposition into sub-questions
        sub_queries = (
            self.decomposer.decompose(standalone)
            if self.use_decomposition
            else [standalone]
        )
        trace.append(
            TraceStep(
                stage="decompose",
                action="split_subqueries",
                latency_ms=0.05,
                details={"sub_queries": sub_queries},
            )
        )

        # 4. Multi-Query expansion + HyDE + RRF Fusion across all branches
        ranked_lists: dict[str, list[RetrievalResult]] = {}
        t_ret = time.perf_counter()
        for sq_idx, sq in enumerate(sub_queries):
            variants = self.expander.expand(sq) if self.use_multi_query else [sq]
            for v_idx, variant in enumerate(variants):
                ranked_lists[f"dense_sq{sq_idx}_v{v_idx}"] = self._retrieve_with_optional_filter(
                    variant, filters, top_k=6
                )
            # Sparse BM25 branch on sub-query
            bm25_hits = self.bm25.search(sq, top_k=6)
            if filters:
                filtered_bm25 = [
                    r for r in bm25_hits if self.filter_extractor.matches(r.chunk.metadata, filters)
                ]
                bm25_hits = filtered_bm25 or bm25_hits
            ranked_lists[f"bm25_sq{sq_idx}"] = bm25_hits

            # Optional HyDE branch (embeds hypothetical answer passage)
            if self.use_hyde:
                hypo = self.hyde.transform(sq)
                ranked_lists[f"hyde_sq{sq_idx}"] = self._retrieve_with_optional_filter(
                    hypo, filters, top_k=6
                )

        fused = reciprocal_rank_fusion(ranked_lists, k=60, top_k=top_k)
        trace.append(
            TraceStep(
                stage="retrieve_fuse",
                action="multi_branch_rrf",
                latency_ms=(time.perf_counter() - t_ret) * 1000,
                details={"branches": len(ranked_lists), "fused_hits": len(fused)},
            )
        )

        # 5. Grounded generation + memory update
        combined_query = " ".join(sub_queries)
        answer = self.llm.generate(
            "Answer thoroughly using the cited chunks.",
            combined_query,
            contexts=[r.chunk for r in fused],
            query=combined_query,
        )
        abstained = answer.startswith("INSUFFICIENT_CONTEXT")

        # Track entities from both question and retrieved answers for future turns
        tracked = extract_entities(user_query) or extract_entities(answer)
        self.memory.add_turn("user", user_query, entities=tuple(tracked))
        self.memory.add_turn("assistant", answer, entities=tuple(tracked))

        citations = [
            Citation(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.title,
                excerpt=r.chunk.text,
                score=r.score,
            )
            for r in fused
        ]
        return GenerationResult(
            query=user_query,
            answer=answer,
            citations=[] if abstained else citations,
            retrieved=fused,
            abstained=abstained,
            trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
            metadata={"standalone_query": standalone, "sub_queries": sub_queries, "filters": filters},
        )
