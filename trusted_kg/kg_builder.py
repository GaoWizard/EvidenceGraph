from __future__ import annotations

from collections import defaultdict, deque

from .types import TripleDecision, normalize_relation, normalize_text


class KnowledgeGraphBuilder:
    FUNCTIONAL_RELATIONS = {
        "birth_place",
        "birth_date",
        "death_place",
        "death_date",
        "capital_of",
        "ceo_of",
    }

    def __init__(self):
        self._edges: dict[tuple[str, str, str], TripleDecision] = {}
        self._by_head: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        self._by_tail: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        self._head_rel_to_tails: dict[tuple[str, str], set[str]] = defaultdict(set)

    def graph_density_score(self, subject: str, obj: str) -> float:
        s = normalize_text(subject)
        o = normalize_text(obj)
        if not s or not o:
            return 0.0
        degree_s = len(self._by_head.get(s, set())) + len(self._by_tail.get(s, set()))
        degree_o = len(self._by_head.get(o, set())) + len(self._by_tail.get(o, set()))
        score = min(1.0, (degree_s + degree_o) / 10.0)
        return score

    def path_existence_score(self, subject: str, obj: str, max_hops: int = 2) -> float:
        start = normalize_text(subject)
        target = normalize_text(obj)
        if not start or not target:
            return 0.0
        if start == target:
            return 1.0
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            node, hops = queue.popleft()
            if hops >= max_hops:
                continue
            for key in self._by_head.get(node, set()):
                nxt = key[2]
                if nxt == target:
                    return 1.0 if hops == 0 else 0.75
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, hops + 1))
        return 0.0

    def consistency_score(
        self,
        subject: str,
        relation: str,
        obj: str,
    ) -> tuple[float, float, list[str]]:
        notes: list[str] = []
        s = normalize_text(subject)
        r = normalize_relation(relation)
        o = normalize_text(obj)
        contradiction = 0.0
        consistency = 0.5

        existing_tails = self._head_rel_to_tails.get((s, r), set())
        if r in self.FUNCTIONAL_RELATIONS and existing_tails and o not in existing_tails:
            contradiction = 1.0
            consistency = 0.0
            notes.append("functional_relation_conflict")
        elif existing_tails and o in existing_tails:
            consistency = 0.95
            notes.append("existing_fact_support")
        else:
            density = self.graph_density_score(subject, obj)
            path = self.path_existence_score(subject, obj)
            consistency = 0.4 + 0.3 * density + 0.3 * path
            consistency = max(0.0, min(1.0, consistency))
            if path > 0:
                notes.append("path_support")
            if density > 0:
                notes.append("neighbor_support")

        return consistency, contradiction, notes

    def add(self, decision: TripleDecision) -> None:
        triple = decision.candidate
        key = (
            _node_key(triple, "head", triple.subject),
            normalize_relation(triple.canonical_relation or triple.metadata.get("canonical_relation", triple.relation)),
            _node_key(triple, "tail", triple.object),
        )
        existing = self._edges.get(key)
        if existing is not None and existing.calibrated_confidence >= decision.calibrated_confidence:
            return
        self._edges[key] = decision
        h, r, t = key
        self._by_head[h].add(key)
        self._by_tail[t].add(key)
        self._head_rel_to_tails[(h, r)].add(t)

    def accepted_facts(self) -> list[TripleDecision]:
        return list(self._edges.values())

    def count(self) -> int:
        return len(self._edges)

    def all_tuples(self) -> list[tuple[str, str, str]]:
        return list(self._edges.keys())


def _node_key(candidate, side: str, fallback: str) -> str:
    value = ""
    if isinstance(getattr(candidate, "entity_id", None), dict):
        value = str(candidate.entity_id.get(side, "")).strip()
    return normalize_text(value or fallback)
