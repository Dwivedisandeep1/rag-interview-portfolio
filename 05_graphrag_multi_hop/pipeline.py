"""Hybrid GraphRAG pipeline fusing Knowledge Graph traversal with Vector/BM25 retrieval."""

from __future__ import annotations

import importlib
import time
from typing import Sequence

from shared.providers import BaseLLM, ExtractiveGroundedLLM, HashDenseEmbedder
from shared.schemas import Chunk, Citation, Document, GenerationResult, RetrievalResult, TraceStep

from .extractor import RelationTriplet, TripletExtractor
from .knowledge_graph import KnowledgeGraph

_p02 = importlib.import_module("02_hybrid_search_reranking_rag")
HybridRerankRAG = _p02.HybridRerankRAG


class HybridGraphRAG:
    """Combines HippoRAG-style PPR subgraph retrieval with two-stage hybrid chunk RAG."""

    def __init__(self, llm: BaseLLM | None = None, max_hops: int = 2) -> None:
        self.embedder = HashDenseEmbedder()
        self.llm = llm or ExtractiveGroundedLLM(max_sentences=4)
        self.vector_rag = HybridRerankRAG(embedder=self.embedder, llm=self.llm)
        self.extractor = TripletExtractor()
        self.graph = KnowledgeGraph()
        self.max_hops = max_hops

    def index(self, documents: Sequence[Document]) -> tuple[int, int, int]:
        n_chunks = self.vector_rag.index(documents)
        triplets = self.extractor.extract_many(documents)
        for t in triplets:
            self.graph.add_triplet(
                t,
                subj_type=self.extractor.entity_type(t.subject),
                obj_type=self.extractor.entity_type(t.obj),
            )
        return n_chunks, len(self.graph.nodes), len(self.graph.triplets)

    @staticmethod
    def _format_subgraph_chunk(edges: Sequence[RelationTriplet]) -> Chunk:
        lines = [
            f"- {e.subject} --[{e.relation}]--> {e.obj} (source: {e.source_doc_id})"
            for e in edges
        ]
        return Chunk(
            chunk_id="graph-sub",
            doc_id="KG",
            title="Knowledge Graph Multi-Hop Subgraph",
            text=" ".join(lines),
            start_char=0,
            end_char=len(" ".join(lines)),
            metadata={"source": "knowledge_graph", "edge_count": len(edges)},
        )

    def ask(self, query: str, top_k: int = 3) -> GenerationResult:
        t0 = time.perf_counter()
        trace: list[TraceStep] = []

        # 1. Extract query seed entities & run Personalized PageRank + k-hop expansion
        t_kg = time.perf_counter()
        seeds = self.extractor.find_entities(query)
        subgraph_edges = self.graph.k_hop_subgraph(seeds, max_hops=self.max_hops, max_edges=20)
        ppr_scores = self.graph.personalized_pagerank(seeds)
        top_entities = list(ppr_scores.items())[:8]
        impacted_teams = sorted(
            {
                team
                for seed in seeds
                for team in self.graph.impacted_teams(seed, max_hops=self.max_hops)
            }
        )
        trace.append(
            TraceStep(
                stage="graph_retrieve",
                action=f"k_hop({self.max_hops})+ppr",
                latency_ms=(time.perf_counter() - t_kg) * 1000,
                details={
                    "seeds": seeds,
                    "edges": len(subgraph_edges),
                    "top_ppr_entities": [f"{k}:{v:.2f}" for k, v in top_entities[:5]],
                    "impacted_teams": impacted_teams,
                },
            )
        )

        # 2. Vector + BM25 + Rerank chunk retrieval
        t_vec = time.perf_counter()
        chunk_hits, _ = self.vector_rag.retrieve(query, mode="hybrid_rerank", top_k=top_k)
        trace.append(
            TraceStep(
                stage="vector_retrieve",
                action="hybrid_rerank",
                latency_ms=(time.perf_counter() - t_vec) * 1000,
                details={"docs": [r.chunk.doc_id for r in chunk_hits]},
            )
        )

        # 3. Synthesize combined Graph + Text response
        contexts = [r.chunk for r in chunk_hits]
        if subgraph_edges:
            kg_chunk = self._format_subgraph_chunk(subgraph_edges)
            chunk_hits_with_kg = [
                RetrievalResult(chunk=kg_chunk, score=1.0, retriever="knowledge_graph", rank=1),
                *chunk_hits,
            ]
        else:
            chunk_hits_with_kg = chunk_hits

        text_answer = self.llm.generate(
            "Combine multi-hop graph facts and document chunks accurately with citations.",
            query,
            contexts=contexts,
            query=query,
        )

        parts: list[str] = []
        if impacted_teams:
            parts.append(f"Connected/Impacted Teams (multi-hop graph): {', '.join(impacted_teams)}.")
        if subgraph_edges:
            chain_preview = "; ".join(
                f"{e.subject} --{e.relation}--> {e.obj} [{e.source_doc_id}]"
                for e in subgraph_edges[:6]
            )
            parts.append(f"Graph Paths: {chain_preview}.")
        if not text_answer.startswith("INSUFFICIENT_CONTEXT"):
            parts.append(f"Supporting Docs: {text_answer}")

        final_answer = " ".join(parts) if parts else text_answer
        abstained = not parts and text_answer.startswith("INSUFFICIENT_CONTEXT")

        citations = [
            Citation(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.title,
                excerpt=r.chunk.text,
                score=r.score,
            )
            for r in chunk_hits_with_kg
        ]
        return GenerationResult(
            query=query,
            answer=final_answer,
            citations=[] if abstained else citations,
            retrieved=chunk_hits_with_kg,
            abstained=abstained,
            trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
            metadata={
                "seeds": seeds,
                "impacted_teams": impacted_teams,
                "num_graph_edges": len(subgraph_edges),
                "ppr_top": top_entities[:5],
            },
        )
