# RAG Interview Portfolio (Basic → Production-Grade)

Six **highest-signal, interviewer-favorite RAG architectures** implemented cleanly in Python 3.10+—zero framework magic, zero mandatory paid API keys, runnable offline out of the box, with drop-in production adapters for OpenAI, FAISS, Cross-Encoders, and LangGraph.

> **Why only these 6?** Hiring managers see hundreds of generic *"PDF chatbot with LangChain + Streamlit"* repos. This portfolio intentionally skips shallow wrappers and builds only the architectures interviewers actively probe in AI/ML/LLM Engineer interviews.

## Progression Roadmap

```mermaid
flowchart LR
    P1["01 Foundational RAG\nChunking & Vector Math"] --> P2["02 Hybrid + Rerank\nBM25 + RRF + Cross-Encoder"]
    P2 --> P3["03 Conversational RAG\nRewrite + HyDE + Self-Query"]
    P3 --> P4["04 Agentic CRAG\nState Graph + Self-RAG"]
    P4 --> P5["05 Hybrid GraphRAG\nKG + Multi-Hop + PPR"]
    P5 --> P6["06 Production Suite\nEval + Guardrails + Cache"]
```

| # | Project | Level | Why Interviewers Love It | Key Concepts Implemented |
|---|---|---|---|---|
| 01 | [01_basic_chunking_rag](01_basic_chunking_rag/README.md) | Basic | Tests raw fundamentals without hiding behind LangChain | Fixed/Recursive/Semantic chunking, Cosine/Dot/L2 vector store, JSON persistence, grounded inline citations, abstention |
| 02 | [02_hybrid_search_reranking_rag](02_hybrid_search_reranking_rag/README.md) | Intermediate | #1 production retrieval question (*"dense missed exact IDs"*) | `BM25Okapi` from scratch, Reciprocal Rank Fusion (`RRF`), two-stage reranking, 4-mode ablation study |
| 03 | [03_conversational_query_transform_rag](03_conversational_query_transform_rag/README.md) | Interm–Adv | Real users ask vague, multi-turn, comparative, filtered queries | Sliding-window summary memory, Coreference Rewrite, Multi-Query Expansion, HyDE, Decomposition, Self-Querying metadata filters |
| 04 | [04_agentic_crag_self_rag](04_agentic_crag_self_rag/README.md) | Advanced | #1 modern agentic RAG architecture in 2025–2026 interviews | Explicit state graph, Adaptive Router, Relevance Grader, bounded Corrective Rewrite loop, Fallback search, Hallucination Verifier, Answer Grader, Trace |
| 05 | [05_graphrag_multi_hop](05_graphrag_multi_hop/README.md) | Advanced | Solves multi-hop & blast-radius questions flat RAG misses | Entity/relation triplet extraction, property graph, k-hop BFS traversal, Personalized PageRank (HippoRAG-style), KG + Vector fusion |
| 06 | [06_production_eval_guardrails_rag](06_production_eval_guardrails_rag/README.md) | Production | #1 separator between demo builders and hired engineers | Hit/Recall/Precision/MRR/NDCG@K, RAGAS-style Faithfulness/Relevance/Citation Accuracy, CI regression gates, Prompt-Injection Scanner, PII Redactor, Semantic TTL Cache |

### What Was Intentionally Excluded (and Why)
- Generic PDF/YouTube/CSV Q&A wrappers (low engineering signal; interviewers assume anyone can copy a tutorial).
- Heavy UI-first demos that bury retrieval quality and evaluation behind a chat window.
- Framework-locked spaghetti where you cannot explain the underlying algorithm at a whiteboard.

## Quickstart (Zero External Dependencies)

Requires **Python 3.10+**. Every project runs deterministically offline using the shared pluggable provider layer in [`shared/providers.py`](shared/providers.py).

```bash
# 1. Run the full test suite covering all 6 projects
python -m unittest discover -s tests -v

# 2. Run any project demo directly
python 01_basic_chunking_rag/demo.py
python 02_hybrid_search_reranking_rag/demo.py
python 03_conversational_query_transform_rag/demo.py
python 04_agentic_crag_self_rag/demo.py
python 05_graphrag_multi_hop/demo.py
python 06_production_eval_guardrails_rag/demo.py
```

## Swapping in Real LLMs & Vector Databases

Install optional extras when you want to benchmark with live APIs:

```bash
pip install -r requirements-prod.txt
export OPENAI_API_KEY="sk-..."
```

Every pipeline accepts `embedder`, `llm`, and `reranker` via dependency injection (`BaseEmbedder`, `BaseLLM`, `BaseReranker` in `shared/providers.py`):
- Replace `HashDenseEmbedder` → `OpenAIEmbedderAdapter` (or `SentenceTransformer("BAAI/bge-small-en-v1.5")`)
- Replace `ExtractiveGroundedLLM` → `OpenAILLMAdapter` (or Anthropic/Gemini/Ollama)
- Replace `ExactVectorStore` → `FAISS IndexFlatIP` / `HNSW`, `Qdrant`, or `pgvector`
- Replace `FeatureCrossEncoderReranker` → `CrossEncoder("BAAI/bge-reranker-base")` or Cohere Rerank

## Resume Bullets & Interview Q&A

See **[RESUME_AND_INTERVIEW_GUIDE.md](RESUME_AND_INTERVIEW_GUIDE.md)** for:
- Copy-paste XYZ/STAR resume bullets for each project (with placeholders to fill in *your own* measured benchmarks once you run against a real dataset)
- How to pick which 2–3 projects to list depending on target role (ML Engineer vs AI Engineer vs Backend/LLM Engineer)
- Top 18 interviewer follow-up questions & crisp technical answers
