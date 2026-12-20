"""Demo: Four execution paths through Agentic CRAG + Self-RAG state graph."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.sample_corpus import FALLBACK_WEB_DOCS, SAMPLE_DOCUMENTS

p04 = importlib.import_module("04_agentic_crag_self_rag")
AgenticRAGGraph = p04.AgenticRAGGraph


def main() -> None:
    graph = AgenticRAGGraph(max_rewrites=2)
    n_kb, n_fb = graph.index(SAMPLE_DOCUMENTS, FALLBACK_WEB_DOCS)

    print("=" * 72)
    print(f"PROJECT 04: AGENTIC CRAG + SELF-RAG (KB={n_kb} chunks, Fallback={n_fb} chunks)")
    print("=" * 72)

    scenarios = [
        ("Greeting (Direct Route)", "Hello there!"),
        ("Clean Internal Hit", "What causes ERR-4029 and how do you mitigate it?"),
        ("External Paper (Fallback Route)", "What does NIST SP 800-63B recommend for MFA?"),
        ("Out-of-Domain (Abstain)", "Who won the 2022 World Cup final?"),
    ]

    for label, query in scenarios:
        res = graph.run(query)
        print(f"\n[{label}] Q: {query}")
        print(f"  Route={res.metadata['route']} | Rewrites={res.metadata['rewrites']} | Fallback={res.metadata['used_fallback']} | Abstained={res.abstained}")
        print(f"  Answer: {res.answer}")
        print("  Trace : " + " -> ".join(f"{s.stage}({s.action})" for s in res.trace))


if __name__ == "__main__":
    main()
