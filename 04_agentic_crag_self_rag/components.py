"""Decision nodes for the Agentic CRAG + Self-RAG pipeline."""

from __future__ import annotations

import re
from typing import Sequence

from shared.math_utils import split_sentences, tokenize
from shared.schemas import Chunk, RetrievalResult

from .state import GradeResult, RouteDecision, VerificationResult

_GREETING_PATTERN = re.compile(r"^(hi|hello|hey|thanks|thank you|good morning|good afternoon)\b", re.IGNORECASE)
_EXTERNAL_HINT_PATTERN = re.compile(r"\b(nist|cormack|paper|sp\s*800|external|standard\s+800)\b", re.IGNORECASE)

_REWRITE_HINTS: dict[str, str] = {
    "break": "ERR-4029 ERR-5103 outage timeout error code",
    "fix": "mitigate mitigation rollback recovery steps",
    "slow": "latency p99 timeout gateway spike",
    "safe": "encryption TLS-1.3 AES-256-GCM SOC2 GDPR compliance",
    "pay": "pricing monthly cost billing discount",
    "who": "team squad owner maintains responsible",
    "fail": "failover RTO RPO backup rollback recovery",
}


class QueryRouter:
    """Adaptive RAG router: skips retrieval for greetings, routes external queries to fallback."""

    def route(self, query: str) -> RouteDecision:
        cleaned = query.strip()
        if _GREETING_PATTERN.match(cleaned) and len(cleaned.split()) <= 6:
            return "direct"
        if _EXTERNAL_HINT_PATTERN.search(cleaned):
            return "fallback_web"
        return "vector_kb"


class RelevanceGrader:
    """CRAG-style chunk evaluator scoring whether retrieved chunks support the query."""

    def __init__(self, relevant_threshold: float = 0.28, ambiguous_threshold: float = 0.14) -> None:
        self.relevant_threshold = relevant_threshold
        self.ambiguous_threshold = ambiguous_threshold

    def grade_chunk(self, query: str, chunk: Chunk) -> GradeResult:
        q_tokens = set(tokenize(query, remove_stopwords=True, lowercase=True))
        c_tokens = set(tokenize(f"{chunk.title} {chunk.text}", remove_stopwords=True, lowercase=True))
        if not q_tokens or not c_tokens:
            return GradeResult("irrelevant", 0.0, "empty_tokens")

        overlap = len(q_tokens & c_tokens) / len(q_tokens)
        id_bonus = sum(0.25 for tok in (q_tokens & c_tokens) if re.search(r"\d|-", tok))
        score = min(1.0, overlap + id_bonus)

        if score >= self.relevant_threshold:
            return GradeResult("relevant", score, f"overlap={overlap:.2f}")
        if score >= self.ambiguous_threshold:
            return GradeResult("ambiguous", score, f"partial_overlap={overlap:.2f}")
        return GradeResult("irrelevant", score, f"low_overlap={overlap:.2f}")

    def grade_batch(
        self,
        query: str,
        results: Sequence[RetrievalResult],
    ) -> tuple[list[RetrievalResult], str]:
        kept: list[RetrievalResult] = []
        best_score = 0.0
        for res in results:
            grade = self.grade_chunk(query, res.chunk)
            best_score = max(best_score, grade.score)
            res.metadata = {**res.metadata, "grade": grade.label, "grade_score": round(grade.score, 3)}
            if grade.label == "relevant":
                kept.append(res)

        if kept:
            return kept, "relevant"
        if best_score >= self.ambiguous_threshold:
            return list(results[:2]), "ambiguous"
        return [], "irrelevant"


class CorrectiveRewriter:
    """Rewrites poorly performing queries using domain disambiguation terms."""

    def rewrite(self, query: str, attempt: int) -> str:
        lower = query.lower()
        hints: list[str] = []
        for trigger, expansion in _REWRITE_HINTS.items():
            if trigger in lower:
                hints.append(expansion)
        if hints:
            return f"{query.strip()} {' '.join(hints)}"
        if attempt == 1:
            return f"{query.strip()} policy standard architecture runbook"
        return f"{query.strip()} CloudNova documentation specification"


class HallucinationVerifier:
    """Self-RAG groundedness check: verifies each sentence is supported by retrieved chunks."""

    def __init__(self, support_threshold: float = 0.50) -> None:
        self.support_threshold = support_threshold

    def verify(self, answer: str, chunks: Sequence[Chunk]) -> VerificationResult:
        if answer.startswith("INSUFFICIENT_CONTEXT"):
            return VerificationResult(grounded=True, score=1.0, unsupported_claims=[])

        evidence_tokens: set[str] = set()
        for chunk in chunks:
            evidence_tokens.update(tokenize(f"{chunk.title} {chunk.text}", remove_stopwords=True))

        # Strip inline citation labels before checking claim tokens
        cleaned = re.sub(r"\[[^\]]+?:[^\]]+?\]", "", answer)
        claims = split_sentences(cleaned)
        if not claims:
            return VerificationResult(grounded=False, score=0.0, unsupported_claims=[answer])

        supported = 0
        unsupported: list[str] = []
        for claim in claims:
            c_tokens = set(tokenize(claim, remove_stopwords=True))
            if not c_tokens:
                continue
            ratio = len(c_tokens & evidence_tokens) / len(c_tokens)
            if ratio >= self.support_threshold:
                supported += 1
            else:
                unsupported.append(claim)

        total = max(1, supported + len(unsupported))
        score = supported / total
        return VerificationResult(
            grounded=(len(unsupported) == 0 and score >= self.support_threshold),
            score=score,
            unsupported_claims=unsupported,
        )


class AnswerGrader:
    """Checks whether the grounded answer actually addresses the user's question."""

    def resolves(self, query: str, answer: str) -> bool:
        if not answer or answer.startswith("INSUFFICIENT_CONTEXT"):
            return False
        q_tokens = set(tokenize(query, remove_stopwords=True))
        a_tokens = set(tokenize(answer, remove_stopwords=True))
        if not q_tokens:
            return False
        return (len(q_tokens & a_tokens) / len(q_tokens)) >= 0.25
