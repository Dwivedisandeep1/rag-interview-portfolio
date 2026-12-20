"""Demo: Multi-hop blast-radius & ownership reasoning with Hybrid GraphRAG."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.sample_corpus import SAMPLE_DOCUMENTS

p05 = importlib.import_module("05_graphrag_multi_hop")
HybridGraphRAG = p05.HybridGraphRAG


def main() -> None:
    rag = HybridGraphRAG(max_hops=2)
    n_chunks, n_nodes, n_edges = rag.index(SAMPLE_DOCUMENTS)

    print("=" * 72)
    print(f"PROJECT 05: HYBRID GRAPHRAG ({n_chunks} chunks | {n_nodes} nodes | {n_edges} edges)")
    print("=" * 72)

    queries = [
        "Which teams are impacted by the Aurora Primary migration?",
        "What services and teams are affected by ERR-5103 and INC-2025-11?",
    ]
    for q in queries:
        res = rag.ask(q, top_k=2)
        print(f"\nQ: {q}")
        print(f"  Seed Entities  : {res.metadata['seeds']}")
        print(f"  Impacted Teams : {res.metadata['impacted_teams']}")
        print(f"  Top PPR Nodes  : {[(k, round(v, 3)) for k, v in res.metadata['ppr_top']]}")
        print(f"  Answer         : {res.answer}")


if __name__ == "__main__":
    main()
