"""Project 06: Production RAG Evaluation, CI Regression Gates, Guardrails & Caching."""

from .cache import CacheEntry, SemanticTTLCache
from .evaluator import EvalReport, RegressionEvaluator
from .guardrails import GuardrailVerdict, PIIRedactor, PromptInjectionScanner
from .metrics import (
    answer_relevance_score,
    citation_accuracy_score,
    context_precision_score,
    context_recall_score,
    faithfulness_score,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "hit_at_k",
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "faithfulness_score",
    "answer_relevance_score",
    "context_precision_score",
    "context_recall_score",
    "citation_accuracy_score",
    "PromptInjectionScanner",
    "PIIRedactor",
    "GuardrailVerdict",
    "CacheEntry",
    "SemanticTTLCache",
    "EvalReport",
    "RegressionEvaluator",
]
