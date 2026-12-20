# 03 — Conversational & Query Transformation RAG

**Level:** Intermediate–Advanced

Solves real user query messiness before retrieval:
- **`memory.py`**: `SlidingWindowSummaryMemory` (verbatim recent window + rolling compact summary)
- **`query_transforms.py`**:
  - `QueryRewriter` — coreference resolution (`"its keys"` → `"Enterprise authentication"`)
  - `MultiQueryExpander` — synonym/declarative query variants
  - `HyDETransformer` — Hypothetical Document Embeddings
  - `QueryDecomposer` — splits comparative/compound questions into atomic sub-queries
  - `MetadataFilterExtractor` — Self-Querying structured filters (`year`, `department`, `doc_type`, `tier`)
- **`pipeline.py`**: Fuses Dense + Multi-Query + BM25 + HyDE across sub-queries via RRF with safe zero-hit filter fallback.

## Run
```bash
python 03_conversational_query_transform_rag/demo.py
```
