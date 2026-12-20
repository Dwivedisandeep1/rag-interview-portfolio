# Resume Bullets & Interview Preparation Guide

> **Golden rule for resumes:** Run each demo (or swap in a public benchmark like BEIR/FiQA/HotpotQA with real embeddings) and replace `[X%]` placeholders with **your actual measured numbers**. Interviewers immediately probe metrics and will spot invented figures.

## Which Projects to Highlight by Target Role

- **Junior / Mid AI or GenAI Engineer:** Highlight **01 + 02 + 04** (fundamentals → hybrid retrieval → agentic CRAG)
- **Applied ML / Search / NLP Engineer:** Highlight **02 + 05 + 06** (BM25/RRF/reranking → GraphRAG/PPR → offline eval & CI gates)
- **Senior / Production LLM Engineer:** Highlight **02 + 04 + 06** (retrieval precision → self-healing bounded state graphs → eval, OWASP guardrails, caching/cost)

---

## Copy-Paste Resume Bullets (XYZ Format)

### Project 01 — Foundational RAG & Chunking Lab
- Built a vendor-agnostic RAG pipeline in Python implementing Fixed-Size, Recursive Boundary-Aware, and Embedding-Based Semantic chunking alongside Cosine/Dot/L2 vector indexing with JSON persistence, inline `[doc_id:chunk_id]` citations, and similarity-threshold abstention.
- Benchmarked chunking strategies across `[N]` enterprise documents, comparing index size, retrieval latency, and `Hit@3` (`[X%]` → `[Y%]`) with zero framework dependencies.

### Project 02 — Hybrid Search + RRF + Reranking RAG
- Engineered a two-stage hybrid retrieval engine combining from-scratch `BM25Okapi` sparse search and dense vector search fused via Reciprocal Rank Fusion (`k=60`) with a pluggable Cross-Encoder reranking stage.
- Ran controlled 4-mode ablations (dense-only, BM25-only, RRF hybrid, hybrid+rerank) demonstrating exact-ID query gains (`MRR@3`: `[X]` → `[Y]` on error codes/acronyms) while preserving semantic paraphrase recall.

### Project 03 — Conversational & Query Transformation RAG
- Designed a multi-turn RAG pipeline featuring token-bounded sliding-window summary memory, coreference query rewriting, Multi-Query expansion, HyDE hypothetical document embeddings, comparative query decomposition, and self-querying metadata pre-filtering (`year`, `department`, `doc_type`, `tier`).
- Improved multi-turn and multi-part retrieval coverage (`Recall@3`: `[X%]` → `[Y%]`) by fusing parallel sub-query and HyDE branches via RRF with graceful fallback when strict filters return zero hits.

### Project 04 — Agentic Self-Corrective RAG (CRAG + Self-RAG)
- Implemented an explicit, observable state-graph RAG engine (adaptive query router, chunk relevance grader, bounded corrective query-rewrite loop, fallback knowledge source, claim-level hallucination verifier, and answer-quality grader) with structured per-node latency traces.
- Prevented runaway agent loops and unsupported hallucinations via capped rewrite retries (`max_rewrites=2`) and automatic abstention when groundedness fell below threshold.

### Project 05 — Hybrid GraphRAG (Knowledge Graph + Vector)
- Built a Hybrid GraphRAG system extracting typed entity-relation triplets (`team`, `service`, `database`, `error`, `incident`) into a directed property graph and combining k-hop BFS blast-radius traversal + Personalized PageRank (HippoRAG-style) with hybrid chunk retrieval.
- Solved multi-hop ownership and migration-impact queries that flat chunk RAG failed to connect, returning auditable graph path citations alongside supporting source documents.

### Project 06 — Production RAG Evaluation, Guardrails & Semantic Caching
- Developed a CI-ready RAG evaluation and security suite computing `Hit@K`, `Recall@K`, `Precision@K`, `MRR@K`, `NDCG@K`, RAGAS-style `Faithfulness`, `Answer Relevance`, `Context Precision/Recall`, and `Citation Accuracy` with automated pass/fail regression gates and JSON reports.
- Hardened RAG egress against OWASP LLM risks via direct/indirect prompt-injection filtering of untrusted chunks, PII/secret redaction (email/phone/SSN/API keys), and an LRU/TTL exact+semantic query cache tracking hit rate and estimated cost savings.

---

## Top 18 Interviewer Follow-Up Questions & Crisp Answers

### Fundamentals & Chunking (Project 01)
1. **Why not just stuff whole documents into a 128k–1M context window?**
   Cost scales linearly with tokens, TTFT latency spikes, and attention degrades in the middle ("lost in the middle"). Focused top-k retrieval improves both precision and unit economics.
2. **Fixed-size vs. recursive vs. semantic chunking—how do you choose?**
   Start with recursive boundary-aware (fast, preserves sentences/paragraphs, ~256–512 tokens with 10–15% overlap). Use semantic chunking when docs mix topics unpredictably and ingestion cost is acceptable.
3. **Why L2-normalize vectors for cosine similarity?**
   Once `||u|| = ||v|| = 1`, cosine similarity equals dot product, which lets ANN indexes (like FAISS `IndexFlatIP`) avoid per-vector norm division at query time.

### Hybrid Retrieval & Reranking (Project 02)
4. **Why does dense vector search fail in enterprise RAG?**
   Bi-encoders compress text into a fixed vector and blur exact rare identifiers (`ERR-4029`, SKUs, versions, legal clause numbers). BM25 catches exact lexical rarity.
5. **Why RRF instead of summing BM25 + cosine scores directly?**
   BM25 is unbounded `[0, ∞)` and corpus-dependent; cosine is bounded `[-1, 1]`. RRF (`sum(1 / (k + rank))`) uses ordinal ranks only, making fusion scale-invariant without brittle calibration.
6. **Bi-encoder vs. Cross-Encoder—why two stages?**
   Bi-encoders precompute doc embeddings once (fast O(log N) ANN recall). Cross-encoders attend jointly across `(query, doc)` tokens (much higher precision) but must run per pair at query time, so you rerank only top 20–50 candidates down to top 5.

### Query Transformations & Memory (Project 03)
7. **When does HyDE help—and when does it hurt?**
   Helps when user queries are short/vague and mismatch formal doc vocabulary. Hurts on exact code/entity lookups or fast-changing facts where the LLM hallucinates wrong terminology inside the hypothetical doc.
8. **How do you handle follow-up pronouns ("What's its limit?")?**
   Rewrite into a standalone query using recent conversation turns + tracked entities *before* retrieval—never feed raw pronouns to the retriever.
9. **Pre-filtering vs. post-filtering metadata in vector DBs?**
   Pre-filtering enforces strict access control (RBAC/tenant isolation) and avoids wasting top-k slots on unauthorized docs. Post-filtering can silently return zero results after fetching top-k.

### Agentic CRAG & Self-RAG (Project 04)
10. **When is Agentic RAG overkill?**
    When latency budgets are strict (<500ms) and single-shot hybrid+rerank already achieves high `Recall@5`. Every routing/grading/rewrite hop adds extra LLM calls and tail latency.
11. **How do you prevent infinite rewrite loops in Agentic RAG?**
    Explicit retry caps (`max_rewrites=2`), deterministic state transitions, per-request token/latency budgets, and graceful abstention or fallback retrieval when retries exhaust.
12. **How do you map this custom state graph to LangGraph?**
    `AgentState` maps to a `TypedDict` state schema, each component (`router`, `retrieve`, `grade_docs`, `rewrite`, `fallback_web`, `generate`, `verify_hallucination`) becomes a graph node, and grading outcomes drive `add_conditional_edges`.

### GraphRAG & Multi-Hop (Project 05)
13. **What exact problem does GraphRAG solve that chunk RAG cannot?**
    Multi-hop relationship queries (*"Which teams own services affected by DB migration X?"*) and global corpus synthesis across entities scattered across multiple disconnected documents.
14. **Why combine Personalized PageRank with vector search instead of graph-only?**
    Graphs capture explicit structure and topology; vector/BM25 captures unstructured prose nuances. Hybrid fusion gets both multi-hop paths and exact supporting sentences.
15. **What is the biggest hidden cost of GraphRAG?**
    Ingestion-time entity resolution & deduplication (merging `"Auth"`, `"Auth Service"`, `"auth-svc"`), schema drift, and LLM extraction cost on large corpora.

### Production Eval, Security & Operations (Project 06)
16. **How do you debug whether a bad RAG answer is a retrieval problem or a generation problem?**
    Measure `Context Recall` / `Recall@K` first! If the right chunk isn't in top-k, fix chunking/retrieval/query transforms. If the right chunk IS in top-k but the answer is wrong or hallucinates, fix prompt grounding, reranking order, or model/faithfulness.
17. **What is indirect prompt injection in RAG and how do you defend it?**
    Malicious instructions hidden inside an indexed/retrieved document hijack the LLM. Defend with content scanning/sanitization before prompt assembly, strict system/data delimiters, least-privilege tool access, and output policy checks.
18. **What are the risks of semantic caching?**
    False-positive cache hits on near-identical queries with opposite intent or different numbers (*"ERR-4029"` vs `"ERR-5103"`), plus **cross-tenant leakage** unless cache keys are strictly namespaced by `tenant_id` and ACL role!
