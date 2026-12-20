"""Explicit state-graph engine implementing Adaptive CRAG + Self-RAG.

Graph topology:
    [Route] --direct--> [Direct Reply] --> END
            --fallback_web--> [Fallback Search] --> [Generate] --> [Verify] --> END
            --vector_kb--> [Hybrid Retrieve] --> [Grade Docs]
                                |
                 +--------------+--------------+
                 |                             |
             relevant                 ambiguous / irrelevant
                 |                             |
                 |                (retries left?) --yes--> [Rewrite Query] --> [Hybrid Retrieve]
                 |                             |
                 |                            no
                 |                             |
                 v                             v
            [Generate] <--- [Fallback Search] (if fallback has relevant hits)
                 |
                 v
     [Hallucination Verify & Answer Grade] --> (pass) END / (fail) Abstain
"""

from __future__ import annotations

import importlib
import time
from typing import Sequence

from shared.providers import BaseLLM, ExtractiveGroundedLLM, HashDenseEmbedder
from shared.schemas import Citation, Document, GenerationResult, TraceStep

from .components import (
    AnswerGrader,
    CorrectiveRewriter,
    HallucinationVerifier,
    QueryRouter,
    RelevanceGrader,
)
from .state import AgentState

_p01 = importlib.import_module("01_basic_chunking_rag")
_p02 = importlib.import_module("02_hybrid_search_reranking_rag")
RecursiveCharacterChunker = _p01.RecursiveCharacterChunker
ExactVectorStore = _p01.ExactVectorStore
HybridRerankRAG = _p02.HybridRerankRAG


class AgenticRAGGraph:
    """Bounded, observable self-corrective RAG graph (zero external dependencies)."""

    def __init__(
        self,
        llm: BaseLLM | None = None,
        max_rewrites: int = 2,
    ) -> None:
        self.embedder = HashDenseEmbedder()
        self.llm = llm or ExtractiveGroundedLLM(max_sentences=3)
        self.kb_rag = HybridRerankRAG(embedder=self.embedder, llm=self.llm)
        self.fallback_store = ExactVectorStore(embedder=self.embedder, metric="cosine")
        self.chunker = RecursiveCharacterChunker(chunk_size=320, overlap_sentences=1)

        self.router = QueryRouter()
        self.doc_grader = RelevanceGrader()
        self.rewriter = CorrectiveRewriter()
        self.verifier = HallucinationVerifier()
        self.answer_grader = AnswerGrader()
        self.max_rewrites = max_rewrites

    def index(
        self,
        kb_documents: Sequence[Document],
        fallback_documents: Sequence[Document] | None = None,
    ) -> tuple[int, int]:
        n_kb = self.kb_rag.index(kb_documents)
        n_fb = 0
        if fallback_documents:
            fb_chunks = self.chunker.chunk_many(fallback_documents)
            self.fallback_store.add(fb_chunks)
            n_fb = len(fb_chunks)
        return n_kb, n_fb

    def _record(self, state: AgentState, stage: str, action: str, t0: float, **details: object) -> None:
        state.trace.append(
            TraceStep(
                stage=stage,
                action=action,
                latency_ms=(time.perf_counter() - t0) * 1000,
                details=dict(details),
            )
        )

    def run(self, query: str, top_k: int = 3) -> GenerationResult:
        t_start = time.perf_counter()
        state = AgentState(
            original_query=query,
            current_query=query,
            max_rewrites=self.max_rewrites,
        )

        # Node 1: Adaptive Route
        t0 = time.perf_counter()
        state.route = self.router.route(query)
        self._record(state, "router", f"route->{state.route}", t0)

        if state.route == "direct":
            state.answer = "Hello! Ask me anything about CloudNova SLAs, error codes, security, migrations, or teams."
            state.answer_resolves_query = True
            return self._to_result(state, t_start)

        # Node 2: Optional direct fallback route
        if state.route == "fallback_web":
            self._run_fallback(state, top_k)
        else:
            # Node 3: Retrieve -> Grade -> Bounded Corrective Rewrite Loop
            while True:
                t0 = time.perf_counter()
                hits, _ = self.kb_rag.retrieve(state.current_query, mode="hybrid_rerank", top_k=top_k)
                state.retrieved = hits
                self._record(
                    state,
                    "retrieve",
                    "hybrid_rerank",
                    t0,
                    query=state.current_query,
                    hits=[f"{r.chunk.doc_id}:{r.chunk.chunk_id}" for r in hits],
                )

                t0 = time.perf_counter()
                # Always grade against original_query so rewrite expansion words cannot cause false positives.
                kept, label = self.doc_grader.grade_batch(state.original_query, hits)
                state.graded_relevant = kept
                state.overall_relevance = label  # type: ignore[assignment]
                self._record(
                    state,
                    "grade_docs",
                    f"label->{label}",
                    t0,
                    kept=len(kept),
                    attempt=state.rewrite_count,
                )

                if label == "relevant":
                    break

                if state.rewrite_count < state.max_rewrites:
                    t0 = time.perf_counter()
                    state.rewrite_count += 1
                    rewritten = self.rewriter.rewrite(state.original_query, state.rewrite_count)
                    state.current_query = rewritten
                    self._record(
                        state,
                        "rewrite",
                        f"corrective_rewrite#{state.rewrite_count}",
                        t0,
                        new_query=rewritten,
                    )
                    continue

                # Exhausted rewrites -> trigger CRAG fallback store
                self._run_fallback(state, top_k)
                break

        # Node 4: Grounded Generation
        if not state.graded_relevant:
            state.answer = "INSUFFICIENT_CONTEXT: Neither internal KB nor fallback sources contained relevant evidence."
            state.abstained = True
            self._record(state, "abstain", "no_relevant_sources", time.perf_counter())
            return self._to_result(state, t_start)

        t0 = time.perf_counter()
        contexts = [r.chunk for r in state.graded_relevant]
        state.answer = self.llm.generate(
            "Answer strictly using cited context chunks.",
            state.original_query,
            contexts=contexts,
            query=state.current_query,
        )
        self._record(state, "generate", "draft_answer", t0, sources=len(contexts))

        # Node 5: Self-RAG Hallucination Verification
        t0 = time.perf_counter()
        ver = self.verifier.verify(state.answer, contexts)
        state.verification = ver
        self._record(
            state,
            "verify_hallucination",
            f"grounded->{ver.grounded}",
            t0,
            score=round(ver.score, 3),
            unsupported=len(ver.unsupported_claims),
        )

        # Node 6: Answer Quality Check
        t0 = time.perf_counter()
        state.answer_resolves_query = self.answer_grader.resolves(state.original_query, state.answer)
        self._record(
            state,
            "grade_answer",
            f"resolves->{state.answer_resolves_query}",
            t0,
        )

        if state.answer.startswith("INSUFFICIENT_CONTEXT") or not ver.grounded or not state.answer_resolves_query:
            state.abstained = True
            if not ver.grounded:
                state.answer = "INSUFFICIENT_CONTEXT: Draft answer failed groundedness verification and was suppressed."
            elif not state.answer_resolves_query and not state.answer.startswith("INSUFFICIENT_CONTEXT"):
                state.answer = "INSUFFICIENT_CONTEXT: Retrieved content did not sufficiently resolve the question."

        return self._to_result(state, t_start)

    def _run_fallback(self, state: AgentState, top_k: int) -> None:
        t0 = time.perf_counter()
        state.used_fallback = True
        fb_hits = self.fallback_store.search(state.original_query, top_k=top_k)
        kept, label = self.doc_grader.grade_batch(state.original_query, fb_hits)
        state.retrieved = fb_hits
        state.graded_relevant = kept if label == "relevant" else []
        state.overall_relevance = "relevant" if state.graded_relevant else "irrelevant"
        self._record(
            state,
            "fallback_web",
            f"search_fallback->{state.overall_relevance}",
            t0,
            hits=len(fb_hits),
            kept=len(state.graded_relevant),
        )

    def _to_result(self, state: AgentState, t_start: float) -> GenerationResult:
        citations = (
            []
            if state.abstained
            else [
                Citation(
                    doc_id=r.chunk.doc_id,
                    chunk_id=r.chunk.chunk_id,
                    title=r.chunk.title,
                    excerpt=r.chunk.text,
                    score=r.score,
                )
                for r in state.graded_relevant
            ]
        )
        return GenerationResult(
            query=state.original_query,
            answer=state.answer,
            citations=citations,
            retrieved=state.graded_relevant,
            abstained=state.abstained,
            trace=state.trace,
            latency_ms=(time.perf_counter() - t_start) * 1000,
            metadata={
                "route": state.route,
                "rewrites": state.rewrite_count,
                "used_fallback": state.used_fallback,
                "grounded": state.verification.grounded if state.verification else None,
                "grounded_score": state.verification.score if state.verification else None,
                "resolves_query": state.answer_resolves_query,
            },
        )
