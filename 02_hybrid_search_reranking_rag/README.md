# 02 — Hybrid Search + RRF + Reranking RAG

**Level:** Intermediate (#1 Production Retrieval Upgrade)

```text
Query ─┬─> Dense Vector Search (top 12) ─┐
       └─> BM25Okapi Sparse (top 12)    ─┴─> RRF Fusion (k=60) ─> Cross-Encoder Rerank ─> Top K ─> LLM
```

- **`bm25.py`**: From-scratch `BM25Okapi` with tunable `k1` (term saturation), `b` (length norm), and Lucene-style non-negative IDF
- **`fusion.py`**: `reciprocal_rank_fusion` (scale-invariant) + `weighted_score_fusion` (min-max normalized)
- **`pipeline.py`**: Controlled 4-mode ablation (`dense_only`, `bm25_only`, `rrf_hybrid`, `hybrid_rerank`)

## Run
```bash
python 02_hybrid_search_reranking_rag/demo.py
```

## Production Swap-Ins
- `BM25Okapi` → Elasticsearch/OpenSearch BM25 or Postgres `tsvector`
- `FeatureCrossEncoderReranker` → `BAAI/bge-reranker-base` or Cohere Rerank API
