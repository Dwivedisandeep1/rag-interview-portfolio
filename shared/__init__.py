"""Shared core primitives used across all 6 RAG portfolio projects."""

from .schemas import (
    Chunk,
    Citation,
    Document,
    GenerationResult,
    RetrievalResult,
    TraceStep,
)
from .math_utils import (
    cosine_similarity,
    dot_product,
    l2_distance,
    l2_normalize,
    min_max_normalize,
    rrf_score,
    split_sentences,
    tokenize,
)
from .providers import (
    BaseEmbedder,
    BaseLLM,
    BaseReranker,
    ExtractiveGroundedLLM,
    FeatureCrossEncoderReranker,
    HashDenseEmbedder,
    OpenAIEmbedderAdapter,
    OpenAILLMAdapter,
)
from .sample_corpus import FALLBACK_WEB_DOCS, SAMPLE_DOCUMENTS, SAMPLE_EVAL_CASES

__all__ = [
    "Chunk",
    "Citation",
    "Document",
    "GenerationResult",
    "RetrievalResult",
    "TraceStep",
    "cosine_similarity",
    "dot_product",
    "l2_distance",
    "l2_normalize",
    "min_max_normalize",
    "rrf_score",
    "split_sentences",
    "tokenize",
    "BaseEmbedder",
    "BaseLLM",
    "BaseReranker",
    "ExtractiveGroundedLLM",
    "FeatureCrossEncoderReranker",
    "HashDenseEmbedder",
    "OpenAIEmbedderAdapter",
    "OpenAILLMAdapter",
    "SAMPLE_DOCUMENTS",
    "FALLBACK_WEB_DOCS",
    "SAMPLE_EVAL_CASES",
]
