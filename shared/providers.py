"""Pluggable provider interfaces + deterministic offline implementations.

Why interviewers love this pattern:
- Zero vendor lock-in (swap OpenAI / Gemini / Ollama / local BGE via one interface)
- Reproducible CI tests without paid API keys or flaky network calls
- Production adapters clearly marked with the exact SDK calls required
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Sequence

from .math_utils import cosine_similarity, l2_normalize, split_sentences, tokenize
from .schemas import Chunk, RetrievalResult


# Lightweight synonym map so the offline dense embedder mimics semantic recall
# (e.g., "outage" <-> "downtime", "cost" <-> "pricing", "sign-in" <-> "authentication").
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("outage", "downtime", "unavailable", "disruption", "incident"),
    ("cost", "price", "pricing", "billing", "fee", "charge", "plan"),
    ("auth", "authentication", "login", "sign-in", "signin", "sso", "oauth", "mfa"),
    ("latency", "slow", "delay", "p99", "response-time", "timeout"),
    ("backup", "snapshot", "restore", "recovery", "dr", "failover", "rpo", "rto"),
    ("security", "encryption", "tls", "aes", "compliance", "soc2", "gdpr", "audit"),
    ("database", "db", "postgres", "aurora", "storage", "replica", "migration"),
    ("scale", "scaling", "autoscaling", "throughput", "traffic", "capacity"),
    ("limit", "quota", "throttle", "rate-limit", "cap"),
    ("team", "owner", "squad", "group", "maintains", "responsible"),
    ("rotate", "rotation", "expire", "expiration", "ttl", "refresh", "revoke"),
    ("deploy", "deployment", "release", "rollout", "canary", "rollback"),
    ("retry", "backoff", "circuit", "fallback", "resilience"),
)

_CANONICAL_CONCEPT: dict[str, str] = {}
for _idx, _group in enumerate(_SYNONYM_GROUPS):
    _tag = f"__concept_{_idx}__"
    for _word in _group:
        _CANONICAL_CONCEPT[_word] = _tag


class BaseEmbedder(ABC):
    """Contract for text embedding models."""

    dimension: int

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-length float vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query (override for asymmetric query/doc models like E5/BGE)."""
        return self.embed_texts([query])[0]


class BaseLLM(ABC):
    """Contract for grounded text generation."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        contexts: Sequence[Chunk] | None = None,
        query: str | None = None,
    ) -> str:
        """Generate a response conditioned on system instructions and context."""


class BaseReranker(ABC):
    """Contract for second-stage cross-encoder style reranking."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Score (query, chunk) pairs jointly and return top_k reranked results."""


class HashDenseEmbedder(BaseEmbedder):
    """Deterministic offline dense embedder using signed feature hashing + subwords.

    Combines:
    1. Exact token features
    2. Character 3-gram subword features (morphological similarity)
    3. Canonical concept features (paraphrase/synonym alignment)

    Produces L2-normalized vectors in R^dim so cosine similarity == dot product.
    Replace with OpenAIEmbedderAdapter or SentenceTransformer in production.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, byteorder="big", signed=False)
        idx = val % self.dimension
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = tokenize(text, remove_stopwords=True, lowercase=True, min_len=2)
        if not tokens:
            return vec

        counts = Counter(tokens)
        for token, freq in counts.items():
            weight = 1.0 + math.log(freq)
            # 1) Exact token feature
            idx, sign = self._hash_feature(f"tok:{token}")
            vec[idx] += sign * weight * 1.4

            # 2) Concept synonym expansion (mimics dense semantic space offline)
            concept = _CANONICAL_CONCEPT.get(token)
            if concept:
                c_idx, c_sign = self._hash_feature(f"con:{concept}")
                vec[c_idx] += c_sign * weight * 1.6

            # 3) Character 3-grams for partial word / plural / inflection matching
            padded = f"<{token}>"
            if len(padded) >= 3 and not re.match(r"^[a-z0-9]+[-._][a-z0-9]+$", token):
                ngram_weight = 0.28 * weight
                for i in range(len(padded) - 2):
                    gram = padded[i : i + 3]
                    g_idx, g_sign = self._hash_feature(f"tri:{gram}")
                    vec[g_idx] += g_sign * ngram_weight

        return l2_normalize(vec)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]


class ExtractiveGroundedLLM(BaseLLM):
    """Deterministic grounded generator that extracts strictly supported sentences.

    Used for offline execution, reproducible ablations, and CI tests.
    Always appends inline chunk citations `[doc_id:chunk_id]` and abstains when
    no sentence in the provided context passes the minimum overlap threshold.
    """

    def __init__(self, max_sentences: int = 3, min_overlap_score: float = 0.14) -> None:
        self.max_sentences = max_sentences
        self.min_overlap_score = min_overlap_score

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        contexts: Sequence[Chunk] | None = None,
        query: str | None = None,
    ) -> str:
        if not contexts or not query:
            return "INSUFFICIENT_CONTEXT: I do not have enough information in the provided documents."

        q_tokens = set(tokenize(query, remove_stopwords=True, lowercase=True))
        if not q_tokens:
            return "INSUFFICIENT_CONTEXT: Please provide a more specific question."

        # Expand query tokens with canonical concept tags for semantic matching
        q_concepts = {_CANONICAL_CONCEPT[t] for t in q_tokens if t in _CANONICAL_CONCEPT}

        scored_sentences: list[tuple[float, str, str]] = []
        seen_normalized: set[str] = set()

        for chunk in contexts:
            for sent in split_sentences(chunk.text):
                norm = re.sub(r"\W+", " ", sent.lower()).strip()
                if len(norm) < 15 or norm in seen_normalized:
                    continue
                seen_normalized.add(norm)

                s_tokens = set(tokenize(sent, remove_stopwords=True, lowercase=True))
                if not s_tokens:
                    continue
                s_concepts = {_CANONICAL_CONCEPT[t] for t in s_tokens if t in _CANONICAL_CONCEPT}

                exact_hits = len(q_tokens & s_tokens)
                concept_hits = len(q_concepts & s_concepts)
                # Reward exact identifiers (numbers/codes) heavily
                id_bonus = sum(
                    0.35 for tok in (q_tokens & s_tokens) if re.search(r"\d|-", tok)
                )
                coverage = (exact_hits + 0.8 * concept_hits) / max(len(q_tokens), 1)
                precision = (exact_hits + 0.6 * concept_hits) / max(len(s_tokens), 1)
                score = 0.7 * coverage + 0.3 * precision + id_bonus

                if score >= self.min_overlap_score:
                    scored_sentences.append((score, sent, chunk.citation_label()))

        if not scored_sentences:
            return "INSUFFICIENT_CONTEXT: I could not find supporting evidence in the retrieved sources."

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = scored_sentences[: self.max_sentences]
        lines = [f"{sent} {label}" for _, sent, label in selected]
        return " ".join(lines)


class FeatureCrossEncoderReranker(BaseReranker):
    """Offline two-stage reranker mimicking Cross-Encoder query-passage interaction.

    Scores joint (query, chunk) signals that bi-encoders miss:
    - Exact query token coverage (especially rare identifiers / error codes)
    - Exact bigram / phrase match
    - Title relevance boost
    - Dense bi-encoder similarity score
    """

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self.embedder = embedder or HashDenseEmbedder()

    def _score_pair(self, query: str, chunk: Chunk, base_score: float) -> float:
        q_tokens = tokenize(query, remove_stopwords=True, lowercase=True)
        c_tokens = tokenize(chunk.text, remove_stopwords=True, lowercase=True)
        t_tokens = tokenize(chunk.title, remove_stopwords=True, lowercase=True)

        if not q_tokens or not c_tokens:
            return base_score

        q_set = set(q_tokens)
        c_set = set(c_tokens)
        t_set = set(t_tokens)

        exact_coverage = len(q_set & c_set) / len(q_set)
        title_coverage = len(q_set & t_set) / len(q_set)

        # Rare / structured code boost (e.g., ERR-4029, v2.4, SOC2)
        code_tokens = [tok for tok in q_set if re.search(r"[\d\-._]", tok)]
        code_match = (
            sum(1 for tok in code_tokens if tok in c_set) / len(code_tokens)
            if code_tokens
            else 0.0
        )

        # Exact phrase / bigram overlap (order-aware interaction)
        q_lower = " ".join(q_tokens)
        c_lower = " ".join(c_tokens)
        q_bigrams = [
            f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
        ]
        bigram_hits = (
            sum(1 for bg in q_bigrams if bg in c_lower) / len(q_bigrams)
            if q_bigrams
            else 0.0
        )
        phrase_bonus = 0.20 if (len(q_tokens) >= 2 and q_lower in c_lower) else 0.0

        # Joint dense cosine similarity
        q_vec = self.embedder.embed_query(query)
        c_vec = self.embedder.embed_texts([chunk.text])[0]
        dense_sim = max(0.0, cosine_similarity(q_vec, c_vec))

        return (
            0.34 * exact_coverage
            + 0.24 * code_match
            + 0.14 * bigram_hits
            + 0.10 * title_coverage
            + 0.18 * dense_sim
            + phrase_bonus
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        reranked: list[RetrievalResult] = []
        for item in candidates:
            ce_score = self._score_pair(query, item.chunk, item.score)
            reranked.append(
                RetrievalResult(
                    chunk=item.chunk,
                    score=ce_score,
                    retriever="reranker",
                    metadata={**item.metadata, "pre_rerank_score": item.score},
                )
            )
        reranked.sort(key=lambda r: r.score, reverse=True)
        top = reranked[:top_k]
        for idx, res in enumerate(top, start=1):
            res.rank = idx
        return top


class OpenAIEmbedderAdapter(BaseEmbedder):
    """Drop-in production adapter for OpenAI embeddings (`pip install openai`)."""

    def __init__(self, model: str = "text-embedding-3-small", dimension: int = 1536) -> None:
        self.model = model
        self.dimension = dimension
        self._api_key = os.getenv("OPENAI_API_KEY")

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Use HashDenseEmbedder for offline mode.")
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install openai") from exc

        client = OpenAI(api_key=self._api_key)
        response = client.embeddings.create(model=self.model, input=list(texts))
        return [item.embedding for item in response.data]


class OpenAILLMAdapter(BaseLLM):
    """Drop-in production adapter for OpenAI chat models (`pip install openai`)."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self._api_key = os.getenv("OPENAI_API_KEY")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        contexts: Sequence[Chunk] | None = None,
        query: str | None = None,
    ) -> str:
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Use ExtractiveGroundedLLM for offline mode.")
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install openai") from exc

        client = OpenAI(api_key=self._api_key)
        completion = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return completion.choices[0].message.content or ""
