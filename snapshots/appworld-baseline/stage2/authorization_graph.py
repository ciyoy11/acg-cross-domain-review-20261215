"""Deterministic authorization-maintenance helpers; no model or tool execution.

Dependency maps use ``node -> direct parents``. Components are diagnostics,
not a substitute for directed invalidation. Read covers describe declared
capabilities, not evidence that a tool has actually returned successfully.
"""
from __future__ import annotations

import copy
import heapq
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


def _names(values: Iterable[str], *, field: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field} must be a collection of nonempty strings")
    try:
        result = frozenset(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a collection of nonempty strings") from exc
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{field} must contain nonempty strings")
    return result


def _normalise_dependencies(dependencies: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    if not isinstance(dependencies, Mapping):
        raise ValueError("dependencies must map node names to parent collections")
    graph: dict[str, tuple[str, ...]] = {}
    for node, parents in dependencies.items():
        if not isinstance(node, str) or not node:
            raise ValueError("dependency node names must be nonempty strings")
        graph[node] = tuple(sorted(_names(parents, field=f"parents[{node}]")))
    # A parent without a derivation is an input/witness leaf, not a missing rule.
    for parents in tuple(graph.values()):
        for parent in parents:
            graph.setdefault(parent, ())
    return dict(sorted(graph.items()))


def strongly_connected_components(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Iterative Tarjan SCC, including singleton nodes; stable output order."""
    graph = _normalise_dependencies(dependencies)
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []

    def discover(node: str) -> None:
        indices[node] = low[node] = len(indices)
        stack.append(node)
        on_stack.add(node)

    for root in graph:
        if root in indices:
            continue
        discover(root)
        frames = [(root, iter(graph[root]))]
        while frames:
            node, neighbours = frames[-1]
            try:
                parent = next(neighbours)
            except StopIteration:
                frames.pop()
                if low[node] == indices[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(tuple(sorted(component)))
                if frames:
                    caller = frames[-1][0]
                    low[caller] = min(low[caller], low[node])
                continue
            if parent not in indices:
                discover(parent)
                frames.append((parent, iter(graph[parent])))
            elif parent in on_stack:
                low[node] = min(low[node], indices[parent])
    return tuple(sorted(components))


class DependencyCycleError(ValueError):
    def __init__(self, cycles: tuple[tuple[str, ...], ...]):
        self.cycles = cycles
        super().__init__("Dependency cycles: " + "; ".join("[" + ", ".join(c) + "]" for c in cycles))


def validate_dependency_dag(dependencies: Mapping[str, Iterable[str]]) -> list[str]:
    """Return stable parent-first Kahn order; report exact cyclic SCCs on error."""
    graph = _normalise_dependencies(dependencies)
    children: dict[str, list[str]] = {node: [] for node in graph}
    indegree = {node: len(parents) for node, parents in graph.items()}
    for node, parents in graph.items():
        for parent in parents:
            children[parent].append(node)
    frontier = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(frontier)
    order: list[str] = []
    while frontier:
        node = heapq.heappop(frontier)
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(frontier, child)
    if len(order) != len(graph):
        cycles = tuple(c for c in strongly_connected_components(graph)
                       if len(c) > 1 or c[0] in graph[c[0]])
        raise DependencyCycleError(cycles)
    return order


def validate_derivation_dependencies(rules: Iterable[Mapping[str, Any]]) -> list[str]:
    """Validate declared ACG rule dependencies, returning rule outputs in order.

    This diagnoses graph structure only, not expression types, policy meaning,
    authority correctness, or atomic execution. The caller configures ``acg``
    on its Python path, as GuardV2 already does.
    """
    from acg.core import expression_atoms

    by_output: dict[str, Mapping[str, Any]] = {}
    for rule in rules:
        if not isinstance(rule, Mapping) or "expression" not in rule:
            raise ValueError("each derivation must contain output and expression")
        output = rule.get("output")
        if not isinstance(output, str) or not output:
            raise ValueError("derivation output must be a nonempty string")
        if output in by_output:
            raise ValueError(f"duplicate derivation output: {output}")
        by_output[output] = rule
    graph = {}
    for output, rule in by_output.items():
        parents = expression_atoms(rule["expression"])
        authority = rule.get("authority")
        if isinstance(authority, Mapping) and "predicate" in authority:
            parents |= expression_atoms(authority["predicate"])
        graph[output] = parents & by_output.keys()
    return validate_dependency_dag(graph)


def weakly_connected_components(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Undirected component statistics; connected does not mean affected."""
    graph = _normalise_dependencies(dependencies)
    neighbours = {node: set(parents) for node, parents in graph.items()}
    for node, parents in graph.items():
        for parent in parents:
            neighbours[parent].add(node)
    unseen = set(graph)
    components: list[tuple[str, ...]] = []
    for root in graph:
        if root not in unseen:
            continue
        unseen.remove(root)
        pending = [root]
        component = []
        while pending:
            node = pending.pop()
            component.append(node)
            for neighbour in neighbours[node]:
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    pending.append(neighbour)
        components.append(tuple(sorted(component)))
    return tuple(sorted(components))


@dataclass(frozen=True)
class ReadCandidate:
    id: str
    covers: frozenset[str]
    cost: float = 1.0
    tool_payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("read candidate id must be a nonempty string")
        object.__setattr__(self, "covers", _names(self.covers, field=f"covers[{self.id}]"))
        if isinstance(self.cost, bool) or not isinstance(self.cost, (int, float)):
            raise ValueError("read candidate cost must be finite and strictly positive")
        if not math.isfinite(self.cost) or self.cost <= 0:
            raise ValueError("read candidate cost must be finite and strictly positive")
        object.__setattr__(self, "cost", float(self.cost))
        if self.tool_payload is not None:
            if not isinstance(self.tool_payload, Mapping):
                raise ValueError("tool_payload must be a JSON object or None")
            payload = copy.deepcopy(dict(self.tool_payload))
            try:
                json.dumps(payload, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("tool_payload must be a JSON object") from exc
            object.__setattr__(self, "tool_payload", payload)

    @property
    def call_key(self) -> tuple[str, str]:
        if self.tool_payload is None:
            return ("id", self.id)
        return ("payload", json.dumps(self.tool_payload, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False))


@dataclass(frozen=True)
class ReadCoverPlan:
    selected: tuple[ReadCandidate, ...]
    required: frozenset[str]
    covered: frozenset[str]
    uncovered: frozenset[str]
    total_cost: float

    @property
    def read_ids(self) -> tuple[str, ...]:
        return tuple(candidate.id for candidate in self.selected)

    @property
    def complete(self) -> bool:
        """Declared cover completeness; actual observations still need checking."""
        return not self.uncovered


def _unique_reads(candidates: Iterable[ReadCandidate]) -> list[ReadCandidate]:
    by_id: dict[str, ReadCandidate] = {}
    by_call: dict[tuple[str, str], ReadCandidate] = {}
    for candidate in candidates:
        if not isinstance(candidate, ReadCandidate):
            raise ValueError("candidates must contain ReadCandidate objects")
        previous = by_id.get(candidate.id)
        if previous is not None and (previous.call_key != candidate.call_key or
                                    previous.covers != candidate.covers or previous.cost != candidate.cost):
            raise ValueError(f"conflicting declarations for read id {candidate.id}")
        by_id[candidate.id] = candidate
        previous = by_call.get(candidate.call_key)
        if previous is not None:
            if previous.covers != candidate.covers or previous.cost != candidate.cost:
                raise ValueError(f"conflicting coverage or cost for the same read call: {candidate.id}")
            if previous.id < candidate.id:
                continue
        by_call[candidate.call_key] = candidate
    return sorted(by_call.values(), key=lambda candidate: candidate.id)


def greedy_shared_witness_cover(
    missing_by_action: Mapping[str, Iterable[str]],
    candidates: Iterable[ReadCandidate],
) -> ReadCoverPlan:
    """Weighted greedy declared cover, never a claim of global optimality.

    The next read maximises new required witnesses / declared cost. Ties use
    lower cost, then lexical read id. Witness identifiers are opaque: callers
    must include entity scope, and this function never merges different keys.
    Duplicate identical calls are dispatched at most once in this plan.
    """
    if not isinstance(missing_by_action, Mapping):
        raise ValueError("missing_by_action must be a mapping")
    required: set[str] = set()
    for action, missing in missing_by_action.items():
        if not isinstance(action, str) or not action:
            raise ValueError("action identifiers must be nonempty strings")
        required.update(_names(missing, field=f"missing[{action}]"))
    available = _unique_reads(candidates)
    uncovered = set(required)
    selected: list[ReadCandidate] = []
    while uncovered:
        useful = [candidate for candidate in available if candidate.covers & uncovered]
        if not useful:
            break
        best = min(useful, key=lambda c: (-len(c.covers & uncovered) / c.cost, c.cost, c.id))
        selected.append(best)
        uncovered.difference_update(best.covers)
        available.remove(best)
    return ReadCoverPlan(tuple(selected), frozenset(required), frozenset(required - uncovered),
                         frozenset(uncovered), sum(c.cost for c in selected))
