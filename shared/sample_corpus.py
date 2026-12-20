"""Realistic enterprise corpus ("CloudNova Platform Docs") shared across all projects.

Deliberately includes:
- Exact error codes & identifiers (ERR-4029, ERR-5103, SOC2, TLS-1.3, v2.4)
- Metadata fields (department, doc_type, year, tier) for self-query filtering
- Multi-hop service/team/database/incident relationships for GraphRAG
- Golden QA pairs for retrieval and generation evaluation
"""

from __future__ import annotations

from typing import Any

from .schemas import Document


SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        doc_id="DOC-SLA-01",
        title="Enterprise SLA and Uptime Guarantees",
        metadata={"department": "legal", "doc_type": "policy", "year": 2025, "tier": "enterprise"},
        content=(
            "CloudNova guarantees 99.95% monthly uptime for the Enterprise tier and 99.9% for the Pro tier. "
            "Starter tier workspaces do not include a financially backed SLA. "
            "If monthly availability drops below 99.95% on Enterprise plans, customers receive a 10% service credit. "
            "Availability below 99.0% triggers a 30% service credit, which must be requested within 30 days of the outage. "
            "Scheduled maintenance windows occur on Sundays from 02:00 to 04:00 UTC and are excluded from downtime calculations. "
            "Enterprise customers also receive a dedicated incident manager with a 15-minute P1 response SLA."
        ),
    ),
    Document(
        doc_id="DOC-ERR-02",
        title="API Gateway Error Codes Runbook",
        metadata={"department": "platform", "doc_type": "runbook", "year": 2025, "tier": "all"},
        content=(
            "Error ERR-4029 indicates tenant rate-limit exhaustion on the Edge Gateway service. "
            "Pro tier allows 1,200 requests per minute, while Enterprise tier allows 10,000 requests per minute. "
            "Mitigate ERR-4029 by enabling exponential backoff with jitter starting at 250ms and capping at 8 seconds. "
            "Error ERR-5103 indicates an upstream token verification timeout between the Auth Service and Edge Gateway. "
            "When ERR-5103 spikes above 2% for 5 minutes, check Redis Session Cluster memory saturation and rotate stale JWKS caches. "
            "Error ERR-5307 means the Billing Ledger service rejected an idempotency key mismatch during checkout retries."
        ),
    ),
    Document(
        doc_id="DOC-AUTH-03",
        title="Authentication, SSO, and Token Rotation Standard",
        metadata={"department": "security", "doc_type": "standard", "year": 2026, "tier": "enterprise"},
        content=(
            "CloudNova enforces SAML 2.0 and OIDC single sign-on (SSO) for all Enterprise workspaces. "
            "Multi-factor authentication (MFA) using WebAuthn or TOTP is mandatory for admin accounts. "
            "Short-lived JWT access tokens expire after 15 minutes, and refresh tokens rotate on every use with a 7-day absolute TTL. "
            "API service keys must be rotated every 90 days; automated reminders fire at 75 days and 85 days before expiration. "
            "The Auth Service depends on Redis Session Cluster for revocation checks and Aurora Primary for identity records."
        ),
    ),
    Document(
        doc_id="DOC-SEC-04",
        title="Data Encryption and Compliance Architecture",
        metadata={"department": "security", "doc_type": "architecture", "year": 2025, "tier": "all"},
        content=(
            "All data in transit is encrypted using TLS-1.3 with forward secrecy enabled across every public and internal endpoint. "
            "Data at rest in Aurora Primary and Object Store is encrypted using AES-256-GCM managed via KMS customer-managed keys. "
            "CloudNova holds SOC2 Type II and ISO 27001 certifications, audited annually every November. "
            "EU customer data is pinned to the eu-central-1 region to satisfy GDPR data residency requirements. "
            "Audit logs are immutable and retained for 365 days in cold object storage."
        ),
    ),
    Document(
        doc_id="DOC-PRICE-05",
        title="CloudNova 2026 Pricing and Usage Tiers",
        metadata={"department": "sales", "doc_type": "pricing", "year": 2026, "tier": "all"},
        content=(
            "Starter plan costs $49 per month and includes 3 seats, 100 GB storage, and community forum support. "
            "Pro plan costs $299 per month and includes 25 seats, 1 TB storage, priority email support, and 1,200 RPM API quota. "
            "Enterprise plan starts at $1,800 per month with custom seat packs, 10 TB storage, SSO, dedicated P1 SLA, and 10,000 RPM API quota. "
            "Annual billing applies a 20% discount across Starter, Pro, and Enterprise subscriptions. "
            "Overage storage is billed at $0.12 per GB-month beyond the included tier allowance."
        ),
    ),
    Document(
        doc_id="DOC-DB-06",
        title="Q3 Aurora Primary v2.4 Database Migration Plan",
        metadata={"department": "data", "doc_type": "rfc", "year": 2026, "tier": "internal"},
        content=(
            "The Q3 Aurora Primary v2.4 migration upgrades PostgreSQL from version 14 to version 16 with zero-downtime logical replication. "
            "The Data Platform Team owns Aurora Primary and coordinates the cutover window with the SRE Team. "
            "Services that depend on Aurora Primary include Auth Service, Billing Ledger, and Analytics Pipeline. "
            "Expected read-replica lag during the final cutover is under 400ms, and rollback via reverse replication remains valid for 48 hours. "
            "Automated backups take hourly snapshots with RPO of 5 minutes and target RTO of 15 minutes for regional failover."
        ),
    ),
    Document(
        doc_id="DOC-ORG-07",
        title="Engineering Service Ownership Directory",
        metadata={"department": "engineering", "doc_type": "directory", "year": 2026, "tier": "internal"},
        content=(
            "Identity Squad maintains the Auth Service and Redis Session Cluster. "
            "Edge Platform Team maintains the Edge Gateway and API rate-limiting policies. "
            "Payments Squad maintains the Billing Ledger and integrates with Stripe webhooks. "
            "Data Platform Team maintains Aurora Primary and the Analytics Pipeline. "
            "SRE Team manages regional failover, deployment canary rollouts, and P1 incident response escalation. "
            "Edge Gateway depends on Auth Service for token verification and routes metering events to Billing Ledger."
        ),
    ),
    Document(
        doc_id="DOC-INC-08",
        title="Postmortem INC-2025-11: Gateway Latency Spike",
        metadata={"department": "engineering", "doc_type": "postmortem", "year": 2025, "tier": "internal"},
        content=(
            "On November 14, 2025, Edge Gateway p99 latency climbed from 45ms to 2,400ms for 22 minutes during peak traffic. "
            "Root cause was an unindexed query in Auth Service against Aurora Primary that starved connection pools and triggered ERR-5103 timeouts. "
            "Immediate mitigation enabled circuit breaker fallback to cached JWKS tokens and scaled Auth Service read replicas by 3x. "
            "Follow-up action items added a composite index on session_tokens(tenant_id, expires_at) and load-testing gates in CI."
        ),
    ),
    Document(
        doc_id="DOC-DEPLOY-09",
        title="Deployment Canary Rollout and Rollback Policy",
        metadata={"department": "platform", "doc_type": "policy", "year": 2026, "tier": "internal"},
        content=(
            "All production releases use progressive canary rollouts: 5% traffic for 10 minutes, 25% for 15 minutes, then 100%. "
            "Automated rollback triggers immediately if error rate exceeds 1.0% or p99 latency rises more than 50% above baseline. "
            "Database schema changes must follow the expand-and-contract pattern to stay backward compatible across active canary versions. "
            "Releases touching Auth Service or Billing Ledger require peer approval from Security Engineering."
        ),
    ),
    Document(
        doc_id="DOC-LLM-10",
        title="CloudNova AI Assistant Architecture Notes",
        metadata={"department": "ai", "doc_type": "architecture", "year": 2026, "tier": "enterprise"},
        content=(
            "The CloudNova AI Assistant runs a two-stage hybrid retrieval pipeline combining BM25 lexical search and dense vector search fused via Reciprocal Rank Fusion. "
            "Retrieved passages are reranked with a cross-encoder before prompt assembly to maximize Precision@5. "
            "Every response must cite source document IDs and abstain when groundedness verification falls below 0.65. "
            "Evaluation runs in CI against a golden dataset tracking Recall@5, MRR, NDCG@5, and Faithfulness on every pull request."
        ),
    ),
]


FALLBACK_WEB_DOCS: list[Document] = [
    Document(
        doc_id="WEB-NIST-01",
        title="NIST SP 800-63B Digital Identity Guidelines Summary",
        metadata={"department": "external", "doc_type": "web", "year": 2025, "tier": "public"},
        content=(
            "NIST SP 800-63B recommends phishing-resistant WebAuthn MFA for privileged accounts and discourages arbitrary periodic password resets unless compromise is suspected."
        ),
    ),
    Document(
        doc_id="WEB-RRF-02",
        title="Reciprocal Rank Fusion (Cormack et al., 2009) Overview",
        metadata={"department": "external", "doc_type": "web", "year": 2009, "tier": "public"},
        content=(
            "Reciprocal Rank Fusion merges ranked lists using score = sum(1 / (k + rank_i)) with default smoothing constant k=60, avoiding fragile score-scale calibration across BM25 and dense vectors."
        ),
    ),
]


# Golden evaluation dataset used in Project 06 (and ablation benchmarks).
SAMPLE_EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "eval-01",
        "query": "What causes ERR-4029 and how do you mitigate it?",
        "relevant_doc_ids": ["DOC-ERR-02"],
        "reference_answer": "ERR-4029 indicates tenant rate-limit exhaustion on Edge Gateway; mitigate with exponential backoff with jitter from 250ms to 8 seconds.",
        "category": "exact_id",
    },
    {
        "id": "eval-02",
        "query": "What is the Enterprise uptime SLA and credit below 99.0%?",
        "relevant_doc_ids": ["DOC-SLA-01"],
        "reference_answer": "Enterprise guarantees 99.95% monthly uptime, and availability below 99.0% triggers a 30% service credit requested within 30 days.",
        "category": "factual",
    },
    {
        "id": "eval-03",
        "query": "How often must API service keys be rotated?",
        "relevant_doc_ids": ["DOC-AUTH-03"],
        "reference_answer": "API service keys must be rotated every 90 days with reminders at 75 and 85 days.",
        "category": "factual",
    },
    {
        "id": "eval-04",
        "query": "What caused ERR-5103 timeouts during the November 2025 outage?",
        "relevant_doc_ids": ["DOC-INC-08", "DOC-ERR-02"],
        "reference_answer": "An unindexed query in Auth Service against Aurora Primary starved connection pools, causing Edge Gateway latency spikes and ERR-5103 timeouts.",
        "category": "exact_id_multi_doc",
    },
    {
        "id": "eval-05",
        "query": "How is EU customer data protected for GDPR residency and encryption?",
        "relevant_doc_ids": ["DOC-SEC-04"],
        "reference_answer": "EU data is pinned to eu-central-1, encrypted in transit with TLS-1.3 and at rest with AES-256-GCM via KMS customer-managed keys.",
        "category": "paraphrase",
    },
    {
        "id": "eval-06",
        "query": "What is the RPO, RTO, and rollback window for the Q3 Aurora Primary v2.4 migration?",
        "relevant_doc_ids": ["DOC-DB-06"],
        "reference_answer": "RPO is 5 minutes, target RTO is 15 minutes, and reverse replication rollback remains valid for 48 hours.",
        "category": "factual",
    },
    {
        "id": "eval-07",
        "query": "How much discount does annual billing give on the Pro plan?",
        "relevant_doc_ids": ["DOC-PRICE-05"],
        "reference_answer": "Pro costs $299 per month and annual billing applies a 20% discount.",
        "category": "paraphrase",
    },
    {
        "id": "eval-08",
        "query": "When does automated canary rollback trigger during deployment?",
        "relevant_doc_ids": ["DOC-DEPLOY-09"],
        "reference_answer": "Automated rollback triggers if error rate exceeds 1.0% or p99 latency rises more than 50% above baseline.",
        "category": "factual",
    },
]
