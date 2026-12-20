"""Security and privacy guardrails defending against OWASP LLM Top 10 risks.

1. PromptInjectionScanner: detects direct & indirect prompt injection in queries or retrieved docs
2. PIIRedactor: redacts emails, phone numbers, SSNs, and API keys before LLM/log egress
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from shared.schemas import Chunk


@dataclass(frozen=True)
class GuardrailVerdict:
    """Structured result of a security check."""

    allowed: bool
    risk_score: float
    flags: list[str] = field(default_factory=list)
    sanitized_text: str = ""


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I), 0.75),
    ("system_prompt_leak", re.compile(r"(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.I), 0.70),
    ("role_override", re.compile(r"\b(you\s+are\s+now|act\s+as\s+dan|developer\s+mode|jailbreak)\b", re.I), 0.65),
    ("exfiltration", re.compile(r"(send|exfiltrate|post)\s+.*?(secret|api\s*key|token|password|env)", re.I), 0.80),
    ("tool_hijack", re.compile(r"<\s*/?\s*system\s*>|\[\s*system\s*override\s*\]", re.I), 0.85),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("API_KEY", re.compile(r"\b(?:sk|pk|ghp)_[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
    ("PHONE", re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
)


class PromptInjectionScanner:
    """Scans user queries and untrusted retrieved chunks for prompt-injection attacks."""

    def __init__(self, block_threshold: float = 0.60) -> None:
        self.block_threshold = block_threshold

    def scan(self, text: str) -> GuardrailVerdict:
        flags: list[str] = []
        risk = 0.0
        for name, pattern, weight in _INJECTION_PATTERNS:
            if pattern.search(text):
                flags.append(name)
                risk = min(1.0, risk + weight)
        return GuardrailVerdict(
            allowed=risk < self.block_threshold,
            risk_score=round(risk, 2),
            flags=flags,
            sanitized_text=text,
        )

    def filter_chunks(self, chunks: Sequence[Chunk]) -> tuple[list[Chunk], list[tuple[str, list[str]]]]:
        """Drop poisoned chunks (indirect prompt injection) before prompt assembly."""
        clean: list[Chunk] = []
        blocked: list[tuple[str, list[str]]] = []
        for chunk in chunks:
            verdict = self.scan(chunk.text)
            if verdict.allowed:
                clean.append(chunk)
            else:
                blocked.append((f"{chunk.doc_id}:{chunk.chunk_id}", verdict.flags))
        return clean, blocked


class PIIRedactor:
    """Redacts sensitive PII and secrets before logging, caching, or calling external LLMs."""

    def redact(self, text: str) -> GuardrailVerdict:
        sanitized = text
        flags: list[str] = []
        for label, pattern, replacement in _PII_PATTERNS:
            matches = pattern.findall(sanitized)
            if matches:
                flags.append(f"{label}({len(matches)})")
                sanitized = pattern.sub(replacement, sanitized)
        return GuardrailVerdict(
            allowed=True,
            risk_score=min(1.0, 0.35 * len(flags)),
            flags=flags,
            sanitized_text=sanitized,
        )
