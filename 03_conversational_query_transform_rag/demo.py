"""Demo: Multi-turn follow-up resolution, HyDE, metadata filtering, and decomposition."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.sample_corpus import SAMPLE_DOCUMENTS

p03 = importlib.import_module("03_conversational_query_transform_rag")
ConversationalRAG = p03.ConversationalRAG


def main() -> None:
    rag = ConversationalRAG()
    rag.index(SAMPLE_DOCUMENTS)

    turns = [
        "Tell me about the 2026 Enterprise authentication standard.",
        "How often do its keys rotate?",  # Pronoun "its" resolved via memory!
        "Compare Pro and Enterprise on pricing and API rate limits.",  # Decomposed into 2 sub-queries!
    ]

    print("=" * 72)
    print("PROJECT 03: CONVERSATIONAL & QUERY TRANSFORMATION RAG")
    print("=" * 72)

    for idx, query in enumerate(turns, start=1):
        res = rag.chat(query, top_k=3)
        print(f"\nTurn {idx} User: {query}")
        print(f"  Rewritten   : {res.metadata['standalone_query']}")
        print(f"  Sub-queries : {res.metadata['sub_queries']}")
        print(f"  Filters     : {res.metadata['filters']}")
        print(f"  Answer      : {res.answer}")


if __name__ == "__main__":
    main()
