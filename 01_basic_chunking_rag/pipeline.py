"""End-to-end Foundational RAG pipeline with grounding, citations, and abstention."""

from __future__ import annotations

import time
from typing import Sequence

from shared.providers import BaseEmbedder, BaseLLM, ExtractiveGroundedLLM, HashDenseEmbedder
from shared.schemas import Citation, Document, GenerationResult, TraceStep

from .chunkers import BaseChunker, RecursiveCharacterChunker
from .vector_store import ExactVectorStore, Metric

SYSTEM_PROMPT = (
    "You are a factual enterprise assistant. Answer ONLY using the provided context chunks. "
    "Cite every claim inline using [doc_id:chunk_id]. If the context is insufficient, "
    "respond with INSUFFICIENT_CONTEXT and do not speculate."
)


class FoundationalRAG:
    """Clean reference implementation of classic Naive/Foundational RAG."""

    def __init__(
        self,
        chunker: BaseChunker | None = None,
        embedder: BaseEmbedder | None = None,
        llm: BaseLLM | None = None,
        metric: Metric = "cosine",
        min_retrieval_score: float = 0.08,
    ) -> None:
        self.chunker = chunker or RecursiveCharacterChunker()
        self.embedder = embedder or HashDenseEmbedder()
        self.llm = llm or ExtractiveGroundedLLM()
        self.store = ExactVectorStore(embedder=self.embedder, metric=metric)
        self.min_retrieval_score = min_retrieval_score

    def index(self, documents: Sequence[Document]) -> int:
        """Chunk, embed, and store documents. Returns total chunk count."""
        chunks = self.chunker.chunk_many(documents)
        self.store.add(chunks)
        return len(chunks)

    def _build_prompt(self, query: str, contexts: Sequence[Citation]) -> str:
        blocks = [f"[{c.doc_id}:{c.chunk_id}] {c.title}\n{c.excerpt}" for c in contexts]
        return f"Context:\n{chr(10).join(blocks)}\n\nQuestion: {query}\nAnswer:"

    def ask(self, query: str, top_k: int = 3) -> GenerationResult:
        """Retrieve top_k chunks and generate a strictly cited answer."""
        t0 = time.perf_counter()
        trace: list[TraceStep] = []

        t_ret = time.perf_counter()
        retrieved = self.store.search(query, top_k=top_k)
        ret_ms = (time.perf_counter() - t_ret) * 1000
        trace.append(
            TraceStep(
                stage="retrieve",
                action=f"dense_search(top_k={top_k})",
                latency_ms=ret_ms,
                details={
                    "chunker": self.chunker.name,
                    "hits": [f"{r.chunk.doc_id}:{r.chunk.chunk_id}" for r in retrieved],
                    "top_score": round(retrieved[0].score, 4) if retrieved else 0.0,
                },
            )
        )

        # Abstain early if best match is below similarity threshold
        if not retrieved or retrieved[0].score < self.min_retrieval_score:
            total_ms = (time.perf_counter() - t0) * 1000
            return GenerationResult(
                query=query,
                answer="INSUFFICIENT_CONTEXT: No relevant documents passed the retrieval threshold.",
                citations=[],
                retrieved=retrieved,
                abstained=True,
                trace=trace,
                latency_ms=total_ms,
            )

        citations = [
            Citation(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.title,
                excerpt=r.chunk.text,
                score=r.score,
            )
            for r in retrieved
        ]
        user_prompt = self._build_prompt(query, citations)

        t_gen = time.perf_counter()
        answer = self.llm.generate(
            SYSTEM_PROMPT,
            user_prompt,
            contexts=[r.chunk for r in retrieved],
            query=query,
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000
        abstained = answer.startswith("INSUFFICIENT_CONTEXT")

        trace.append(
            TraceStep(
                stage="generate",
                action="grounded_synthesis",
                latency_ms=gen_ms,
                details={"abstained": abstained, "num_context_chunks": len(retrieved)},
            )
        )

        return GenerationResult(
            query=query,
            answer=answer,
            citations=[] if abstained else citations,
            retrieved=retrieved,
            abstained=abstained,
            trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
