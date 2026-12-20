"""Core data contracts shared across all RAG architectures.

Strong typed dataclasses keep retrieval, ranking, generation, citation tracking,
and observability decoupled from any single vector database or LLM vendor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A raw source document ingested into a RAG pipeline."""

    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """An indexable slice of a source Document with provenance metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0

    def citation_label(self) -> str:
        """Compact citation tag suitable for grounded LLM prompts."""
        return f"[{self.doc_id}:{self.chunk_id}]"


@dataclass
class RetrievalResult:
    """A ranked chunk returned by a retriever or reranker."""

    chunk: Chunk
    score: float
    retriever: str
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Citation:
    """Explicit mapping from an answer claim to its supporting chunk."""

    doc_id: str
    chunk_id: str
    title: str
    excerpt: str
    score: float


@dataclass
class TraceStep:
    """Structured observability record emitted by each pipeline stage."""

    stage: str
    action: str
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    """Final grounded response returned by any RAG pipeline."""

    query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievalResult] = field(default_factory=list)
    abstained: bool = False
    trace: list[TraceStep] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
