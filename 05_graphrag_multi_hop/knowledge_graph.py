"""Lightweight property Knowledge Graph supporting multi-hop BFS and Personalized PageRank."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .extractor import RelationTriplet


@dataclass
class GraphNode:
    """Typed entity node inside the knowledge graph."""

    name: str
    node_type: str = "concept"
    doc_ids: set[str] = field(default_factory=set)


class KnowledgeGraph:
    """Directed property graph with bidirectional traversal helpers for GraphRAG."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.out_edges: dict[str, list[RelationTriplet]] = defaultdict(list)
        self.in_edges: dict[str, list[RelationTriplet]] = defaultdict(list)
        self.triplets: list[RelationTriplet] = []

    def add_node(self, name: str, node_type: str = "concept", doc_id: str | None = None) -> None:
        if name not in self.nodes:
            self.nodes[name] = GraphNode(name=name, node_type=node_type)
        if doc_id:
            self.nodes[name].doc_ids.add(doc_id)

    def add_triplet(self, triplet: RelationTriplet, subj_type: str = "concept", obj_type: str = "concept") -> None:
        self.add_node(triplet.subject, subj_type, triplet.source_doc_id)
        self.add_node(triplet.obj, obj_type, triplet.source_doc_id)
        self.out_edges[triplet.subject].append(triplet)
        self.in_edges[triplet.obj].append(triplet)
        self.triplets.append(triplet)

    def k_hop_subgraph(
        self,
        seed_entities: Sequence[str],
        max_hops: int = 2,
        max_edges: int = 25,
    ) -> list[RelationTriplet]:
        """Collect all edges reachable within max_hops (undirected traversal for blast radius)."""
        visited_nodes: set[str] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        collected: list[RelationTriplet] = []
        queue: deque[tuple[str, int]] = deque()

        for seed in seed_entities:
            if seed in self.nodes and seed not in visited_nodes:
                visited_nodes.add(seed)
                queue.append((seed, 0))

        while queue and len(collected) < max_edges:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors = list(self.out_edges.get(current, [])) + list(self.in_edges.get(current, []))
            for edge in neighbors:
                key = (edge.subject, edge.relation, edge.obj)
                if key not in seen_edges:
                    seen_edges.add(key)
                    collected.append(edge)
                    if len(collected) >= max_edges:
                        break
                other = edge.obj if edge.subject == current else edge.subject
                if other not in visited_nodes:
                    visited_nodes.add(other)
                    queue.append((other, depth + 1))

        return collected

    def personalized_pagerank(
        self,
        seed_entities: Iterable[str],
        *,
        alpha: float = 0.85,
        iterations: int = 25,
    ) -> dict[str, float]:
        """Power-iteration Personalized PageRank (HippoRAG-style graph retrieval).

        Ranks all entities in the graph by proximity and structural importance
        relative to the seed entities extracted from the user query.
        """
        seeds = [s for s in seed_entities if s in self.nodes]
        if not seeds or not self.nodes:
            return {}

        all_nodes = list(self.nodes.keys())
        restart = {n: (1.0 / len(seeds) if n in seeds else 0.0) for n in all_nodes}
        scores = dict(restart)

        # Build undirected adjacency for symmetric multi-hop relevance flow
        adj: dict[str, set[str]] = {n: set() for n in all_nodes}
        for edge in self.triplets:
            adj[edge.subject].add(edge.obj)
            adj[edge.obj].add(edge.subject)

        for _ in range(iterations):
            new_scores = {n: (1.0 - alpha) * restart[n] for n in all_nodes}
            for node, neighbors in adj.items():
                if not neighbors:
                    continue
                share = alpha * scores[node] / len(neighbors)
                for nbr in neighbors:
                    new_scores[nbr] += share
            scores = new_scores

        return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))

    def impacted_teams(self, seed_entity: str, max_hops: int = 3) -> list[str]:
        """Return all team nodes reachable from a database/service/incident (blast radius)."""
        subgraph = self.k_hop_subgraph([seed_entity], max_hops=max_hops, max_edges=50)
        teams: set[str] = set()
        for edge in subgraph:
            for endpoint in (edge.subject, edge.obj):
                node = self.nodes.get(endpoint)
                if node and node.node_type == "team":
                    teams.add(endpoint)
        return sorted(teams)
