# 05 — Hybrid GraphRAG (Multi-Hop KG + Vector Fusion)

**Level:** Advanced (Senior AI Engineer Differentiator)

```mermaid
flowchart LR
    DP[Data Platform Team] -->|owns| DB[(Aurora Primary)]
    AS[Auth Service] -->|depends_on| DB
    BL[Billing Ledger] -->|depends_on| DB
    AP[Analytics Pipeline] -->|depends_on| DB
    ID[Identity Squad] -->|maintains| AS
    PS[Payments Squad] -->|maintains| BL
    EG[Edge Gateway] -->|depends_on| AS
```

- **`extractor.py`**: Extracts typed entity-relation triplets (`team`, `service`, `database`, `error`, `incident`)
- **`knowledge_graph.py`**: Bidirectional k-hop BFS subgraph retrieval + **Personalized PageRank (PPR)** (HippoRAG-style)
- **`pipeline.py`**: Combines multi-hop graph paths & impacted teams with two-stage hybrid chunk retrieval

## Run
```bash
python 05_graphrag_multi_hop/demo.py
```

## Production Swap-Ins
- `KnowledgeGraph` → Neo4j / Amazon Neptune / NetworkX
- `TripletExtractor` → Structured-output LLM extraction + entity canonicalization/resolution
