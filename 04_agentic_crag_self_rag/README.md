# 04 — Agentic Self-Corrective RAG (CRAG + Self-RAG)

**Level:** Advanced (Top Modern Interview Architecture)

```mermaid
flowchart TD
    Q[User Query] --> R{Query Router}
    R -- direct --> D[Direct Reply]
    R -- fallback_web --> FB[Fallback Search]
    R -- vector_kb --> RET[Hybrid + Rerank]
    RET --> G{Doc Relevance Grader}
    G -- relevant --> GEN[Grounded Generate]
    G -- "ambiguous / irrelevant" --> CHK{Retries Left?}
    CHK -- yes --> RW[Corrective Rewrite] --> RET
    CHK -- no --> FB
    FB --> GEN
    GEN --> V{Hallucination Verifier}
    V -- grounded --> AG[Answer Grader] --> OUT[Cited Response]
    V -- unsupported --> ABS[Safe Abstention]
```

- **`state.py`**: `AgentState`, `RouteDecision`, `GradeResult`, `VerificationResult`
- **`components.py`**: `QueryRouter`, `RelevanceGrader`, `CorrectiveRewriter`, `HallucinationVerifier`, `AnswerGrader`
- **`graph.py`**: Bounded state graph emitting full step-by-step execution traces

## Run
```bash
python 04_agentic_crag_self_rag/demo.py
```

## LangGraph Mapping
Each method in `AgenticRAGGraph` maps 1:1 to a LangGraph node, `AgentState` maps to `TypedDict`, and the retry/fallback checks map to `add_conditional_edges`.
