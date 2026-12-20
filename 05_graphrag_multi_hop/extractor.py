"""Entity & relation triplet extractor (deterministic rules + LLM-pluggable interface).

Extracts directed knowledge-graph triples (subject, relation, object, source_doc_id)
for multi-hop dependency, ownership, error, and incident reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from shared.schemas import Document


@dataclass(frozen=True)
class RelationTriplet:
    """Directed labeled edge extracted from a source document."""

    subject: str
    relation: str
    obj: str
    source_doc_id: str
    evidence: str


_KNOWN_ENTITIES: tuple[tuple[str, str], ...] = (
    ("Identity Squad", "team"),
    ("Edge Platform Team", "team"),
    ("Payments Squad", "team"),
    ("Data Platform Team", "team"),
    ("SRE Team", "team"),
    ("Security Engineering", "team"),
    ("Aurora Primary", "database"),
    ("Redis Session Cluster", "database"),
    ("Object Store", "database"),
    ("Auth Service", "service"),
    ("Edge Gateway", "service"),
    ("Billing Ledger", "service"),
    ("Analytics Pipeline", "service"),
    ("ERR-4029", "error"),
    ("ERR-5103", "error"),
    ("ERR-5307", "error"),
    ("INC-2025-11", "incident"),
    ("PostgreSQL", "technology"),
    ("Stripe", "external"),
)

_ENTITY_TYPE_MAP: dict[str, str] = {name: etype for name, etype in _KNOWN_ENTITIES}

# Ordered relation extraction patterns matched per sentence.
_RELATION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([A-Za-z0-9 \-]+?)\s+maintains?\s+(?:the\s+)?(.+?)(?:\.|and\s+integrates|$)", re.I), "maintains"),
    (re.compile(r"([A-Za-z0-9 \-]+?)\s+owns?\s+(?:the\s+)?(.+?)(?:\.|and\s+coordinates|$)", re.I), "owns"),
    (re.compile(r"([A-Za-z0-9 \-]+?)\s+depends?\s+on\s+(?:the\s+)?(.+?)(?:\.|for\s+|$)", re.I), "depends_on"),
    (re.compile(r"^([A-Za-z0-9 \-]+?)\s+.*?\broutes?\s+(?:\w+\s+){0,4}to\s+([A-Za-z0-9 \-]+)", re.I), "routes_to"),
    (re.compile(r"([A-Za-z0-9 \-]+?)\s+triggered\s+(ERR-\d+)", re.I), "triggered"),
    (re.compile(r"([A-Za-z0-9 \-]+?)\s+upgrades?\s+([A-Za-z0-9 \-]+)", re.I), "upgrades"),
)


class TripletExtractor:
    """Extracts typed entities and relationship triplets from enterprise documents."""

    def entity_type(self, entity: str) -> str:
        return _ENTITY_TYPE_MAP.get(entity, "concept")

    def find_entities(self, text: str) -> list[str]:
        lower = text.lower()
        return [name for name, _ in _KNOWN_ENTITIES if name.lower() in lower]

    def extract_from_document(self, doc: Document) -> list[RelationTriplet]:
        triplets: list[RelationTriplet] = []
        seen: set[tuple[str, str, str]] = set()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.content) if s.strip()]

        for sent in sentences:
            present = self.find_entities(sent)
            if not present:
                continue

            # Explicit clause-level extraction for "Services that depend on X include A, B, and C."
            include_match = re.search(
                r"depend\s+on\s+([A-Za-z0-9 \-]+?)\s+include\s+(.+)\.?$",
                sent,
                re.I,
            )
            if include_match:
                targets = self.find_entities(include_match.group(1))
                sources = self.find_entities(include_match.group(2))
                for src in sources:
                    for tgt in targets:
                        if src != tgt and (src, "depends_on", tgt) not in seen:
                            seen.add((src, "depends_on", tgt))
                            triplets.append(RelationTriplet(src, "depends_on", tgt, doc.doc_id, sent))
                continue

            # Explicit pattern extraction matching canonical entity names
            for pattern, rel in _RELATION_PATTERNS:
                for match in pattern.finditer(sent):
                    subj_candidates = self.find_entities(match.group(1))
                    obj_candidates = self.find_entities(match.group(2))
                    if rel == "routes_to" and subj_candidates:
                        subj_candidates = subj_candidates[:1]
                    for subj in subj_candidates:
                        for obj in obj_candidates:
                            if subj == obj:
                                continue
                            # Handle "maintains X and Y" without merging wrong roles
                            key = (subj, rel, obj)
                            if key not in seen:
                                seen.add(key)
                                triplets.append(RelationTriplet(subj, rel, obj, doc.doc_id, sent))

            # Link postmortem document IDs directly to mentioned incidents/errors/services
            if doc.doc_id.startswith("DOC-INC"):
                inc_match = re.search(r"INC-\d{4}-\d{2}", doc.title)
                if inc_match:
                    inc_id = inc_match.group(0)
                    for ent in present:
                        if ent != inc_id and (inc_id, "affected", ent) not in seen:
                            seen.add((inc_id, "affected", ent))
                            triplets.append(RelationTriplet(inc_id, "affected", ent, doc.doc_id, sent))

            # Fallback co-occurrence for explicit "X ... error ERR-XXXX" runbook clauses
            errs = [e for e in present if self.entity_type(e) == "error"]
            svcs = [e for e in present if self.entity_type(e) in {"service", "database"}]
            if errs and svcs and doc.metadata.get("doc_type") == "runbook":
                for err in errs:
                    for svc in svcs:
                        key = (err, "occurs_in", svc)
                        if key not in seen:
                            seen.add(key)
                            triplets.append(RelationTriplet(err, "occurs_in", svc, doc.doc_id, sent))

        return triplets

    def extract_many(self, documents: Sequence[Document]) -> list[RelationTriplet]:
        all_triplets: list[RelationTriplet] = []
        for doc in documents:
            all_triplets.extend(self.extract_from_document(doc))
        return all_triplets
