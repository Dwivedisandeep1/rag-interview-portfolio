"""Demo: Compare Fixed-Size, Recursive, and Semantic chunking on CloudNova docs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.sample_corpus import SAMPLE_DOCUMENTS, SAMPLE_EVAL_CASES

p01 = importlib.import_module("01_basic_chunking_rag")
FixedSizeChunker = p01.FixedSizeChunker
RecursiveCharacterChunker = p01.RecursiveCharacterChunker
SemanticChunker = p01.SemanticChunker
FoundationalRAG = p01.FoundationalRAG


def main() -> None:
    chunkers = [
        FixedSizeChunker(chunk_size=260, overlap=50),
        RecursiveCharacterChunker(chunk_size=300, overlap_sentences=1),
        SemanticChunker(similarity_threshold=0.20, max_chunk_chars=380),
    ]

    print("=" * 72)
    print("PROJECT 01: FOUNDATIONAL RAG & CHUNKING STRATEGY COMPARISON")
    print("=" * 72)

    for chunker in chunkers:
        rag = FoundationalRAG(chunker=chunker, metric="cosine")
        n_chunks = rag.index(SAMPLE_DOCUMENTS)
        hits = 0
        for case in SAMPLE_EVAL_CASES:
            res = rag.ask(case["query"], top_k=3)
            got_docs = {r.chunk.doc_id for r in res.retrieved}
            if set(case["relevant_doc_ids"]) & got_docs:
                hits += 1
        hit_rate = hits / len(SAMPLE_EVAL_CASES)
        print(f"\nChunker: {chunker.name:<12} | Chunks: {n_chunks:>2} | Hit@3: {hit_rate:.2%}")

    print("\n--- Sample Grounded Answer (Recursive Chunker) ---")
    rag = FoundationalRAG(chunker=RecursiveCharacterChunker())
    rag.index(SAMPLE_DOCUMENTS)
    sample_q = "What is the Enterprise uptime SLA and credit below 99.0%?"
    result = rag.ask(sample_q, top_k=2)
    print(f"Q: {sample_q}")
    print(f"A: {result.answer}")
    print(f"Latency: {result.latency_ms:.2f} ms | Abstained: {result.abstained}")

    print("\n--- Abstention Test (Out-of-Domain Question) ---")
    ood = rag.ask("What is the recipe for sourdough bread?", top_k=2)
    print(f"A: {ood.answer} (abstained={ood.abstained})")


if __name__ == "__main__":
    main()
