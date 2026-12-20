# 01 — Foundational RAG & Chunking Lab

**Level:** Basic (Must-Know Fundamentals)

Implements classic RAG from scratch without framework wrappers:
- **3 chunkers** (`chunkers.py`): `FixedSizeChunker`, `RecursiveCharacterChunker`, `SemanticChunker`
- **Vector index** (`vector_store.py`): `ExactVectorStore` supporting `cosine`, `dot`, and `l2` metrics, metadata pre-filtering, and JSON save/load persistence
- **Pipeline** (`pipeline.py`): `FoundationalRAG` with inline `[doc_id:chunk_id]` citations and similarity-threshold abstention

## Run
```bash
python 01_basic_chunking_rag/demo.py
```

## Production Swap-Ins
- `ExactVectorStore` → `FAISS IndexFlatIP` / `HNSW`, `Qdrant`, or `pgvector`
- `HashDenseEmbedder` → `text-embedding-3-small` or `BAAI/bge-small-en-v1.5`
- `ExtractiveGroundedLLM` → `gpt-4o-mini`, `claude-3-5-sonnet`, or `gemini-2.5-flash`

## Interview Tip
Be ready to explain **chunk size vs. overlap tradeoffs**, why **recursive chunking** beats fixed-size on prose, and why **abstaining below a similarity threshold** cuts hallucinations immediately.
