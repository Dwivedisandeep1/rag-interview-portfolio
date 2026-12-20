# 06 — Production RAG Eval, CI Gate, Guardrails & Semantic Cache

**Level:** Production / Staff-Level (Highest Hiring Signal)

Covers the exact operational topics interviewers ask to separate tutorial builders from production engineers:
- **`metrics.py`**:
  - Retrieval: `hit_at_k`, `recall_at_k`, `precision_at_k`, `mrr_at_k`, `ndcg_at_k`
  - RAGAS-style: `context_precision_score`, `context_recall_score`, `faithfulness_score`, `answer_relevance_score`, `citation_accuracy_score`
- **`evaluator.py`**: Golden-dataset regression runner with pass/fail CI quality gates and JSON export
- **`guardrails.py`**: `PromptInjectionScanner` (blocks direct + indirect prompt injection inside retrieved chunks!) and `PIIRedactor` (email, phone, SSN, API keys)
- **`cache.py`**: `SemanticTTLCache` (exact hash + cosine similarity cache, TTL expiry, LRU eviction, cost-savings telemetry)

## Run
```bash
python 06_production_eval_guardrails_rag/demo.py
```

## Production Swap-Ins
- Rule-based groundedness/faithfulness → LLM-as-Judge (`RAGAS` / `DeepEval` / `TruLens`)
- In-memory `SemanticTTLCache` → Redis Stack / Valkey vector cache (strictly namespaced by `tenant_id` + ACL role!)
