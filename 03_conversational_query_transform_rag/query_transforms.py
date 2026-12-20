"""Query transformation techniques that dramatically improve retrieval recall.

Implements the 5 core patterns interviewers ask about:
1. QueryRewriter: standalone rewrite for follow-up questions with pronouns
2. MultiQueryExpander: diverse query paraphrases to overcome vocabulary mismatch
3. HyDETransformer: Hypothetical Document Embeddings (embed answer-style text)
4. QueryDecomposer: split multi-hop/comparative queries into atomic sub-queries
5. MetadataFilterExtractor: Self-Querying structured metadata filters
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .memory import SlidingWindowSummaryMemory

_PRONOUN_PATTERN = re.compile(r"\b(it|its|they|them|their|that|this|those|these)\b", re.IGNORECASE)

_DOMAIN_EXPANSIONS: dict[str, str] = {
    "outage": "downtime SLA service credit availability incident",
    "downtime": "outage SLA uptime credit availability",
    "cost": "pricing monthly plan fee billing discount",
    "price": "pricing monthly cost tier billing",
    "login": "authentication SSO SAML OIDC MFA token",
    "auth": "authentication SSO MFA JWT token rotation",
    "backup": "snapshot RPO RTO failover recovery disaster",
    "security": "encryption TLS AES SOC2 GDPR compliance",
    "slow": "latency p99 timeout spike",
    "limit": "rate-limit quota RPM ERR-4029 throttle",
    "deploy": "canary rollout rollback release",
    "migration": "upgrade replication cutover Aurora PostgreSQL",
}

_KNOWN_ENTITIES: tuple[str, ...] = (
    "Enterprise", "Pro", "Starter", "Aurora Primary", "Edge Gateway",
    "Auth Service", "Billing Ledger", "Redis Session Cluster",
    "Analytics Pipeline", "ERR-4029", "ERR-5103", "ERR-5307",
    "SOC2", "GDPR", "TLS-1.3", "CloudNova",
)

_DEPARTMENTS = ("legal", "platform", "security", "sales", "data", "engineering", "ai")
_DOC_TYPES = ("policy", "runbook", "standard", "architecture", "pricing", "rfc", "directory", "postmortem")
_TIERS = ("enterprise", "pro", "starter", "internal")


def extract_entities(text: str) -> list[str]:
    """Detect salient domain entities for conversation coreference tracking."""
    lower = text.lower()
    found: list[str] = []
    for entity in _KNOWN_ENTITIES:
        if entity.lower() in lower:
            found.append(entity)
    return found


class QueryRewriter:
    """Rewrites context-dependent follow-ups into standalone retrieval queries."""

    def rewrite(self, query: str, memory: SlidingWindowSummaryMemory) -> str:
        stripped = query.strip()
        if not stripped:
            return stripped

        needs_resolution = bool(_PRONOUN_PATTERN.search(stripped)) or len(stripped.split()) <= 4
        if not needs_resolution:
            return stripped

        # Prefer tracked entities from recent turns; fall back to previous user query terms.
        entities = memory.last_entities()
        if entities:
            anchor = ", ".join(entities[:2])
            if anchor.lower() not in stripped.lower():
                return f"{stripped} (context: {anchor})"

        prev = memory.last_user_query()
        if prev and prev.lower() != stripped.lower():
            return f"{stripped} (following up on: {prev})"

        return stripped


class MultiQueryExpander:
    """Generates alternative phrasings for a query to improve recall via RRF fusion."""

    def __init__(self, max_variants: int = 3) -> None:
        self.max_variants = max_variants

    def expand(self, query: str) -> list[str]:
        variants: list[str] = [query.strip()]
        lower = query.lower()

        # Variant 2: domain-synonym expansion
        added_terms: list[str] = []
        for keyword, expansion in _DOMAIN_EXPANSIONS.items():
            if keyword in lower:
                added_terms.append(expansion)
        if added_terms:
            variants.append(f"{query.strip()} {' '.join(added_terms[:2])}")

        # Variant 3: declarative keyword-focused reformulation (strips question fluff)
        declarative = re.sub(
            r"^(what|how|when|where|why|who|which|does|do|is|are|can)\s+",
            "",
            query.strip().rstrip("?"),
            flags=re.IGNORECASE,
        )
        if declarative and declarative.lower() != query.strip().rstrip("?").lower():
            variants.append(f"{declarative} policy standard specification")

        # Deduplicate while preserving order
        unique: list[str] = []
        seen: set[str] = set()
        for v in variants:
            key = v.lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(v)
        return unique[: self.max_variants]


class HyDETransformer:
    """Hypothetical Document Embeddings (Gao et al., 2022).

    Generates a short declarative pseudo-passage matching the style of indexed
    documents so the embedding lands closer to real answer chunks than a terse question.
    In production, swap `_draft_hypothetical` with a fast LLM call (`gpt-4o-mini`).
    """

    def transform(self, query: str) -> str:
        core = re.sub(
            r"^(what is|what are|how do|how does|how often|when does|why did|tell me about)\s+",
            "",
            query.strip().rstrip("?"),
            flags=re.IGNORECASE,
        )
        extra: list[str] = []
        lower = query.lower()
        for keyword, expansion in _DOMAIN_EXPANSIONS.items():
            if keyword in lower:
                extra.append(expansion)
        hint = " ".join(extra[:2])
        return (
            f"Documentation excerpt regarding {core}. "
            f"According to CloudNova platform specifications, {core} defines the official policy, "
            f"thresholds, and operational steps. {hint}"
        ).strip()


class QueryDecomposer:
    """Splits compound or comparative queries into independent sub-questions."""

    _COMPARE_PATTERN = re.compile(
        r"compare\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\s+(?:on|for|regarding|in)\s+(.+))?$",
        re.IGNORECASE,
    )
    _CONJUNCTION_PATTERN = re.compile(r"\s+(?:and also|and how|and what|also|plus)\s+", re.IGNORECASE)

    def decompose(self, query: str) -> list[str]:
        cleaned = query.strip().rstrip("?")
        cmp_match = self._COMPARE_PATTERN.search(cleaned)
        if cmp_match:
            left = cmp_match.group(1).strip()
            right = cmp_match.group(2).strip()
            aspect = (cmp_match.group(3) or "features, limits, and SLA").strip()
            return [
                f"{left} {aspect}",
                f"{right} {aspect}",
            ]

        parts = [p.strip() for p in self._CONJUNCTION_PATTERN.split(cleaned) if len(p.strip()) >= 8]
        if len(parts) > 1:
            return parts

        return [query.strip()]


class MetadataFilterExtractor:
    """Self-Querying extractor mapping natural-language constraints to metadata filters."""

    def extract(self, query: str) -> dict[str, Any]:
        lower = query.lower()
        filters: dict[str, Any] = {}

        year_match = re.search(r"\b(202\d)\b", lower)
        if year_match:
            filters["year"] = int(year_match.group(1))

        for dept in _DEPARTMENTS:
            if re.search(rf"\b{re.escape(dept)}\b", lower):
                filters["department"] = dept
                break

        for doc_type in _DOC_TYPES:
            if re.search(rf"\b{re.escape(doc_type)}\b", lower):
                filters["doc_type"] = doc_type
                break

        for tier in _TIERS:
            if re.search(rf"\b{re.escape(tier)}\b", lower):
                filters["tier"] = tier
                break

        return filters

    @staticmethod
    def matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        """Return True if chunk metadata satisfies extracted filters (tier='all' matches any tier)."""
        for key, expected in filters.items():
            actual = metadata.get(key)
            if key == "tier" and actual == "all":
                continue
            if actual != expected:
                return False
        return True
