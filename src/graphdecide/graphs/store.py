"""An in-memory graph store with entity linking and bounded traversal.

networkx keeps this dependency-light and fast enough for benchmark sweeps. The
interface mirrors what a Neo4j-backed store would expose, so swapping in Cypher
later touches only this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from graphdecide.corpus.templates import RELATIONS
from graphdecide.schema import Triple
from graphdecide.textutil import tokenize

# Words in a question that hint at a relation, used to rank traversal paths.
RELATION_HINTS: dict[str, list[str]] = {
    "member_of": ["team", "belong", "group", "within", "staff"],
    "reports_to": ["supervises", "manager", "answer", "supervisor", "reports"],
    "works_on": ["assigned", "working", "works", "roster", "staff"],
    "based_in": ["city", "located", "where", "sit", "office", "sits"],
    "owns": ["owns", "under", "accountable", "look", "after", "responsible", "portfolio"],
    "uses": ["technologies", "technology", "made", "built", "stack", "powers", "power"],
    "depends_on": ["upstream", "depends", "waits", "dependency", "feeding"],
    "serves": ["customers", "customer", "clients", "delivers", "receives", "served"],
    "affected": ["disrupted", "suffered", "hit", "knocked", "down", "outage"],
    "root_cause": ["behind", "responsible", "cause", "trigger", "blame"],
}


@dataclass
class GraphStore:
    graph: nx.MultiDiGraph = field(default_factory=nx.MultiDiGraph)
    alias_index: dict[str, str] = field(default_factory=dict)
    entity_types: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------- build
    @classmethod
    def from_triples(
        cls,
        triples: list[Triple],
        entity_types: dict[str, str],
        alias_index: dict[str, str] | None = None,
    ) -> GraphStore:
        g = nx.MultiDiGraph()
        for t in triples:
            g.add_node(t.head, kind=entity_types.get(t.head, "unknown"))
            g.add_node(t.tail, kind=entity_types.get(t.tail, "unknown"))
            g.add_edge(t.head, t.tail, key=t.rel, rel=t.rel, chunk_id=t.chunk_id)
        if alias_index is None:
            alias_index = {name.lower(): name for name in entity_types}
            for name, kind in entity_types.items():
                if kind == "project" and name.lower().startswith("project "):
                    alias_index.setdefault(name[len("Project ") :].lower(), name)
        return cls(graph=g, alias_index=alias_index, entity_types=entity_types)

    # ------------------------------------------------------------- query
    def link_entities(self, text: str) -> list[str]:
        """Longest-match linking of a question onto graph nodes."""
        lowered = text.lower()
        found: list[tuple[int, str]] = []
        taken: list[tuple[int, int]] = []
        for alias in sorted(self.alias_index, key=len, reverse=True):
            i = lowered.find(alias)
            if i < 0:
                continue
            end = i + len(alias)
            if (i > 0 and lowered[i - 1].isalnum()) or (end < len(lowered) and lowered[end].isalnum()):
                continue
            if any(a <= i and end <= b for a, b in taken):
                continue
            name = self.alias_index[alias]
            if name in self.graph:
                taken.append((i, end))
                found.append((i, name))
        found.sort()
        out: list[str] = []
        for _, name in found:
            if name not in out:
                out.append(name)
        return out

    def neighbourhood(self, seeds: list[str], hops: int) -> list[Triple]:
        """All edges within `hops` of the seeds, following both directions."""
        frontier = {s for s in seeds if s in self.graph}
        visited = set(frontier)
        edges: list[Triple] = []
        seen: set[tuple[str, str, str]] = set()
        for _ in range(max(0, hops)):
            nxt: set[str] = set()
            for node in frontier:
                for _, tail, data in self.graph.out_edges(node, data=True):
                    key = (node, data["rel"], tail)
                    if key not in seen:
                        seen.add(key)
                        edges.append(Triple(node, data["rel"], tail, data.get("chunk_id")))
                    if tail not in visited:
                        nxt.add(tail)
                for head, _, data in self.graph.in_edges(node, data=True):
                    key = (head, data["rel"], node)
                    if key not in seen:
                        seen.add(key)
                        edges.append(Triple(head, data["rel"], node, data.get("chunk_id")))
                    if head not in visited:
                        nxt.add(head)
            visited |= nxt
            frontier = nxt
            if not frontier:
                break
        return edges

    def expand(self, seeds: list[str], hops: int) -> list[tuple[Triple, int]]:
        """Breadth-first expansion that remembers how many hops each edge sits from a seed."""
        frontier = {s for s in seeds if s in self.graph}
        visited = set(frontier)
        out: list[tuple[Triple, int]] = []
        seen: set[tuple[str, str, str]] = set()
        for depth in range(1, max(0, hops) + 1):
            nxt: set[str] = set()
            for node in frontier:
                for _, tail, data in self.graph.out_edges(node, data=True):
                    key = (node, data["rel"], tail)
                    if key not in seen:
                        seen.add(key)
                        out.append((Triple(node, data["rel"], tail, data.get("chunk_id")), depth))
                    if tail not in visited:
                        nxt.add(tail)
                for head, _, data in self.graph.in_edges(node, data=True):
                    key = (head, data["rel"], node)
                    if key not in seen:
                        seen.add(key)
                        out.append((Triple(head, data["rel"], node, data.get("chunk_id")), depth))
                    if head not in visited:
                        nxt.add(head)
            visited |= nxt
            frontier = nxt
            if not frontier:
                break
        return out

    def relation_edge_count(self, rel: str) -> int:
        return sum(1 for _, _, d in self.graph.edges(data=True) if d["rel"] == rel)

    def edges_by_relation(self, rel: str) -> list[Triple]:
        out = []
        for head, tail, data in self.graph.edges(data=True):
            if data["rel"] == rel:
                out.append(Triple(head, data["rel"], tail, data.get("chunk_id")))
        return out

    def score_relations(self, question: str) -> dict[str, float]:
        """How strongly each relation is implied by the question wording.

        A hint word shared by several relations says less than one that belongs to
        a single relation, so each word is weighted by how discriminative it is.
        The score saturates, so one strong word is already good evidence.
        """
        words = set(tokenize(question))
        owners: dict[str, int] = {}
        for hints in RELATION_HINTS.values():
            for word in set(hints):
                owners[word] = owners.get(word, 0) + 1
        scores: dict[str, float] = {}
        for rel in RELATIONS:
            matched = words & set(RELATION_HINTS.get(rel, []))
            weight = sum(1.0 / owners[w] for w in matched)
            scores[rel] = weight / (weight + 1.0)
        return scores

    def stats(self) -> dict[str, int]:
        return {"nodes": self.graph.number_of_nodes(), "edges": self.graph.number_of_edges()}
