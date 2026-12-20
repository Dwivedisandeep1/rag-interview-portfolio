"""Typed state schema for the Agentic CRAG + Self-RAG state graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from shared.schemas import RetrievalResult, TraceStep

RouteDecision = Literal["direct", "vector_kb", "fallback_web"]
RelevanceLabel = Literal["relevant", "ambiguous", "irrelevant"]


@dataclass
class GradeResult:
    """Document relevance grading output."""

    label: RelevanceLabel
    score: float
    reason: str


@dataclass
class VerificationResult:
    """Groundedness / hallucination verification result."""

    grounded: bool
    score: float
    unsupported_claims: list[str] = field(default_factory=list)


@dataclass
class AgentState:
    """Mutable graph state passed across nodes (mirrors LangGraph TypedDict state)."""

    original_query: str
    current_query: str
    route: RouteDecision = "vector_kb"
    retrieved: list[RetrievalResult] = field(default_factory=list)
    graded_relevant: list[RetrievalResult] = field(default_factory=list)
    overall_relevance: RelevanceLabel = "ambiguous"
    rewrite_count: int = 0
    max_rewrites: int = 2
    used_fallback: bool = False
    answer: str = ""
    verification: VerificationResult | None = None
    answer_resolves_query: bool = False
    abstained: bool = False
    trace: list[TraceStep] = field(default_factory=list)
