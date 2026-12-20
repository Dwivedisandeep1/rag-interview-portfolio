"""BM25Okapi sparse lexical retriever implemented from scratch.

Formula:
    score(D, Q) = sum_{q in Q} IDF(q) * [ f(q,D) * (k1 + 1) ] / [ f(q,D) + k1 * (1 - b + b * |D| / avgdl) ]

Why interviewers ask about BM25:
Dense embeddings compress text into fixed vectors and routinely drop exact rare
tokens such as error codes (ERR-4029), SKUs, versions (v2.4), and acronyms.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

from shared.math_utils import tokenize
from shared.schemas import Chunk, RetrievalResult


class BM25Okapi:
    """In-memory BM25Okapi index with configurable saturation (k1) and length norm (b)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def fit(self, chunks: Sequence[Chunk]) -> None:
        """Build inverted statistics and IDF table across all chunks."""
        self._chunks = list(chunks)
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for chunk in self._chunks:
            tokens = tokenize(f"{chunk.title} {chunk.text}", remove_stopwords=True, lowercase=True)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self._chunks)
        self._avgdl = sum(self._doc_lens) / n_docs if n_docs else 0.0

        # Lucene/BM25+ safe non-negative IDF variant: log(1 + (N - df + 0.5) / (df + 0.5))
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Score every indexed chunk against the query."""
        q_tokens = tokenize(query, remove_stopwords=True, lowercase=True)
        if not q_tokens or not self._chunks:
            return [0.0] * len(self._chunks)

        scores: list[float] = []
        for tf, doc_len in zip(self._doc_freqs, self._doc_lens):
            length_norm = 1.0 - self.b + self.b * (doc_len / self._avgdl if self._avgdl else 1.0)
            doc_score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * length_norm
                doc_score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(doc_score)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return top_k chunks sorted by BM25Okapi score."""
        scores = self.score_all(query)
        ranked = sorted(
            ((score, chunk) for score, chunk in zip(scores, self._chunks) if score > 0.0),
            key=lambda item: item[0],
            reverse=True,
        )
        results: list[RetrievalResult] = []
        for rank, (score, chunk) in enumerate(ranked[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    retriever="bm25",
                    rank=rank,
                )
            )
        return results
