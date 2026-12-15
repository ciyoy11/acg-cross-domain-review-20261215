"""Cross-obligation dependency analysis, impact classification, and shared read cover.

Implements two iso-functional backends over the exact same algorithm:
  - ``FullRecomputeDependencyPlanner``: stateless full recomputation on each update.
  - ``PersistentIncrementalDependencyPlanner``: persistent read/write entity indices,
    cached partial probes, affected-component Tarjan/Kahn updates, and incremental
    entity-scoped bipartite read coverage.

Design invariants:
  1. Evidence gaps and read providers are strictly entity-scoped (e.g.
     ``orders:#W1:order_status`` vs ``orders:#W2:order_status``), so reading order A
     never counts as covering order B's missing evidence.
  2. Interference checks use declared write-entity vs read-entity overlap rather than
     assuming single-entity isolation; mutating tools with unspecified transitions
     (``predicted_transition is None`` and ``no_state_mutation=False``) are held as
     ``UNCERTAIN_THREAT`` on overlapping/shared scopes instead of assumed harmless.
  3. Spec-level recoverability checks whether a declared domain writer can actually
     restore a violated equality target value (conservative spec-level check, not a
     formal reachability proof).
  4. Alternative options on an ``Obligation`` must fulfill the exact same ``goal_kind``
     (enforced at construction). Multi-node Tarjan SCCs are never placed in the
     ordering-unblocked frontier; bounded combinatorial backtracking over SCC options
     reports explicitly whether the bounded search was exhausted.
  5. Ordering-unblocked (hard in-degree == 0 and no uncertainty holds) only means no
     cross-obligation ordering blocker; real execution still requires full parameters,
     fresh evidence, policies, and native ACG confirmation.
"""

from __future__ import annotations

import copy
import itertools
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .core import (
    REFUTED,
    SATISFIED,
    UNKNOWN,
    AuthorizationClosureEngine,
    expression_atoms,
)
from .mediator import canonical

IMPACT_NONE = "none"
IMPACT_RECOVERABLE_REPAIR = "recoverable_repair"
IMPACT_HARD_CLOSURE = "hard_closure"
IMPACT_UNCERTAIN_THREAT = "uncertain_threat"


@dataclass(frozen=True)
class ObligationOption:
    """One concrete or partially-specified tool option for a user obligation."""

    option_id: str
    tool_name: str
    schema_id: str
    effect_spec: dict[str, Any]
    known_arguments: dict[str, Any] = field(default_factory=dict)
    missing_arguments: tuple[str, ...] = ()
    predicted_transition: dict[str, Any] | None = None
    no_state_mutation: bool = False
    fulfills_goal_kind: str | None = None
    scope_collection: str | None = None
    scope_key: str | None = None
    extra_read_entities: tuple[tuple[str, str], ...] = ()
    extra_write_entities: tuple[tuple[str, str], ...] = ()
    has_valid_approval: bool = False
    reconfirm_cost: float = 1.0
    refresh_read_cost: float = 1.0
    evidence_revision: str | None = None
    dependency_footprint: dict[str, Any] | None = None
    strict_unknown_effects: bool = False
    execution_after: tuple[str, ...] = ()

    @property
    def effective_goal_kind(self) -> str:
        return str(self.fulfills_goal_kind or self.tool_name)


@dataclass(frozen=True)
class Obligation:
    """A pending user requirement, optionally conditional and with same-goal alternatives."""

    obligation_id: str
    options: tuple[ObligationOption, ...]
    goal_kind: str | None = None
    conditional: bool = False
    status: str = "pending"  # pending | completed | dropped

    def __post_init__(self) -> None:
        if not self.options:
            return
        expected = self.goal_kind if self.goal_kind is not None else self.options[0].effective_goal_kind
        for opt in self.options:
            if opt.effective_goal_kind != expected:
                raise ValueError(
                    f"Obligation {self.obligation_id!r} requires all alternatives to fulfill "
                    f"goal_kind={expected!r}, got option {opt.option_id!r} with "
                    f"fulfills_goal_kind={opt.effective_goal_kind!r}"
                )


@dataclass(frozen=True)
class ReadCandidate:
    """A non-mutating read action and the entity-scoped witness keys it provides."""

    read_id: str
    tool_name: str
    arguments: dict[str, Any]
    provides_atoms: tuple[str, ...]
    cost: float = 1.0


@dataclass(frozen=True)
class ImpactEdge:
    """Classified effect of executing ``actor`` on pending ``target``."""

    actor_id: str
    target_id: str
    actor_option_id: str
    target_option_id: str
    impact_type: str
    reason: str
    repair_cost: float = 0.0
    affected_policies: tuple[str, ...] = ()
    touched_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProbeSummary:
    """Partial policy, entity-scoped missing evidence, and read/write footprints."""

    obligation_id: str
    option_id: str
    policy_states: dict[str, str]
    policy_atoms: dict[str, tuple[str, ...]]
    support_atoms: tuple[str, ...]
    missing_atoms: tuple[str, ...]  # strictly entity-scoped keys
    scope_entity: tuple[str, str] | None
    read_entities: tuple[tuple[str, str], ...]
    write_entities: tuple[tuple[str, str], ...]
    transition_unspecified: bool


@dataclass(frozen=True)
class AnalysisReport:
    """Deterministic output of cross-obligation dependency analysis."""

    active_obligations: tuple[str, ...]
    selected_options: dict[str, str]
    impact_edges: tuple[ImpactEdge, ...]
    hard_precedence_edges: tuple[tuple[str, str], ...]  # (must_come_first, must_wait)
    soft_cost_edges: tuple[tuple[str, str, float], ...]  # (actor, target, repair_cost)
    uncertainty_holds: dict[str, tuple[str, ...]]  # held_actor -> blocking target ids
    wcc_components: tuple[tuple[str, ...], ...]
    cyclic_sccs: tuple[tuple[str, ...], ...]
    resolved_cycle_switches: tuple[tuple[str, str, str], ...]  # (obligation, old_opt, new_opt)
    cycle_combinations_tried: int
    cycle_search_exhausted: bool
    ordering_unblocked_frontier: tuple[str, ...]  # ranked by lowest soft repair penalty
    deferred_by_hard_order: dict[str, tuple[str, ...]]
    deferred_by_uncertainty: dict[str, tuple[str, ...]]
    blocked_by_cycle: tuple[str, ...]
    soft_penalties: dict[str, float]
    recommended_read: ReadCandidate | None
    recommended_read_covered: tuple[str, ...]


@dataclass
class WorkCounters:
    """Exact algorithmic work counters for fair full vs incremental comparison."""

    derivation_evals: int = 0
    policy_probes: int = 0
    impact_pair_checks: int = 0
    scc_nodes_visited: int = 0
    read_pair_scans: int = 0
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "derivation_evals": self.derivation_evals,
            "policy_probes": self.policy_probes,
            "impact_pair_checks": self.impact_pair_checks,
            "scc_nodes_visited": self.scc_nodes_visited,
            "read_pair_scans": self.read_pair_scans,
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


WitnessProjector = Callable[
    [ObligationOption, Mapping[str, Any]],
    Mapping[str, Any],
]

AtomScopeResolver = Callable[
    [ObligationOption, str, tuple[str, str] | None, Mapping[str, Any]],
    str,
]


def default_atom_scope_resolver(
    option: ObligationOption,
    atom: str,
    scope_entity: tuple[str, str] | None,
    state_cache: Mapping[str, Any],
) -> str:
    """Qualify a witness atom with its concrete entity key so different objects never collide."""
    if ":" in atom:
        return atom
    if atom in {"authenticated_user_id", "presented_user_id"}:
        return f"global:{atom}"
    if atom.startswith("user_") or atom.startswith("payment_method") or atom.startswith("gift_card"):
        uid = option.known_arguments.get("user_id")
        if uid is None and scope_entity is not None:
            rec = (state_cache.get(scope_entity[0]) or {}).get(scope_entity[1])
            if isinstance(rec, Mapping):
                uid = rec.get("user_id")
        if uid is not None and str(uid).strip():
            return f"users:{uid}:{atom}"
        return f"global:{atom}"
    if scope_entity is not None:
        return f"{scope_entity[0]}:{scope_entity[1]}:{atom}"
    return f"unscoped:{option.option_id}:{atom}"


def _extract_policy_const_guards(
    spec: Mapping[str, Any] | None,
    policy_ids: set[str] | None = None,
) -> dict[str, set[str]]:
    """Extract simple equality guards like order_status == 'pending' from policies."""
    guards: dict[str, set[str]] = defaultdict(set)
    if not spec:
        return guards
    for effect in (spec.get("effects") or {}).values():
        for idx, policy in enumerate(effect.get("policies", [])):
            if isinstance(policy, Mapping) and "expression" in policy:
                pid = str(policy.get("id", idx))
                expr = policy["expression"]
            else:
                pid = str(idx)
                expr = policy
            if policy_ids is not None and pid not in policy_ids:
                continue
            if isinstance(expr, Mapping) and expr.get("op") == "eq":
                args = expr.get("args", [])
                if len(args) == 2:
                    left, right = args
                    if (
                        isinstance(left, Mapping)
                        and "atom" in left
                        and isinstance(right, Mapping)
                        and "const" in right
                    ):
                        guards[str(left["atom"])].add(canonical(right["const"]))
                    elif (
                        isinstance(right, Mapping)
                        and "atom" in right
                        and isinstance(left, Mapping)
                        and "const" in left
                    ):
                        guards[str(right["atom"])].add(canonical(left["const"]))
    return guards


class DomainTransitionModel:
    """Domain-agnostic conservative recoverability index built from recovery_manifest."""

    def __init__(
        self,
        recovery_manifest: Mapping[str, Any],
        effect_specs_by_tool: Mapping[str, Mapping[str, Any]] | None = None,
    ):
        self.recovery_manifest = copy.deepcopy(dict(recovery_manifest))
        self.effect_specs_by_tool = {
            str(k): copy.deepcopy(dict(v))
            for k, v in (effect_specs_by_tool or {}).items()
        }
        self.field_writers: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._build_index()

    def _build_index(self) -> None:
        for tool_name, entry in (self.recovery_manifest.get("tools") or {}).items():
            transition = entry.get("predicted_transition")
            if not isinstance(transition, Mapping):
                continue
            collection = str(transition.get("collection", ""))
            updates = transition.get("field_updates") or {}
            guards = _extract_policy_const_guards(self.effect_specs_by_tool.get(tool_name))
            for field_name, expr in updates.items():
                if not isinstance(expr, Mapping):
                    continue
                is_const = "const" in expr and len(expr) == 1
                self.field_writers[(collection, str(field_name))].append(
                    {
                        "tool": str(tool_name),
                        "is_const": is_const,
                        "const_value": copy.deepcopy(expr["const"]) if is_const else None,
                        "guards": {k: set(v) for k, v in guards.items()},
                    }
                )

    def recoverability_status(
        self,
        collection: str,
        field_name: str,
        from_value: Any,
        *,
        required_const_values: set[str] | None = None,
    ) -> str:
        """Conservative spec-level check for whether (collection, field) can be restored.

        Returns:
          - ``"restorable_const"``: an unguarded declared writer writes a value in ``required_const_values``.
          - ``"restorable_dynamic"``: an unguarded declared writer writes a dynamic atom to this field.
          - ``"non_restorable"``: no declared writer can transition out of ``from_value`` into a
            required value (e.g., ``orders.status = 'pending (item modified)'`` or ``'cancelled'``).
        Note: this is a conservative necessary-condition check against declared specs, not a
        complete multi-step reachability proof.
        """
        writers = self.field_writers.get((collection, field_name), [])
        if not writers:
            return "non_restorable"
        from_canon = canonical(from_value)
        status_atom_candidates = {
            f"{collection[:-1]}_{field_name}" if collection.endswith("s") else f"{collection}_{field_name}",
            field_name,
        }
        has_dynamic = False
        for writer in writers:
            blocked_by_guard = False
            for atom_name, allowed in writer["guards"].items():
                if atom_name in status_atom_candidates and from_canon not in allowed:
                    blocked_by_guard = True
                    break
            if blocked_by_guard:
                continue
            if not writer["is_const"]:
                has_dynamic = True
                continue
            written_canon = canonical(writer["const_value"])
            if written_canon == from_canon:
                continue
            if required_const_values:
                if written_canon in required_const_values:
                    return "restorable_const"
            else:
                return "restorable_const"
        if has_dynamic:
            return "restorable_dynamic"
        return "non_restorable"


def _option_scope_entity(option: ObligationOption) -> tuple[str, str] | None:
    if option.scope_collection and option.scope_key:
        return (str(option.scope_collection), str(option.scope_key))
    transition = option.predicted_transition
    if isinstance(transition, Mapping):
        col = transition.get("collection")
        key_arg = transition.get("key_argument")
        if col and key_arg and key_arg in option.known_arguments:
            val = option.known_arguments[key_arg]
            if val is not None and str(val).strip():
                return (str(col), str(val))
    scope = option.effect_spec.get("authorization_scope")
    if isinstance(scope, Mapping):
        ns = str(scope.get("namespace", ""))
        args = scope.get("arguments") or []
        if ns and len(args) == 1 and args[0] in option.known_arguments:
            val = option.known_arguments[args[0]]
            if val is not None and str(val).strip():
                col = ns if ns.endswith("s") else ns + "s"
                return (col, str(val))
    return None


def _option_read_write_entities(
    option: ObligationOption,
    scope_entity: tuple[str, str] | None,
    support_atoms: tuple[str, ...],
    state_cache: Mapping[str, Any],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...], bool]:
    """Compute grounded (read_entities, write_entities, transition_unspecified)."""
    reads: set[tuple[str, str]] = set(option.extra_read_entities)
    writes: set[tuple[str, str]] = set(option.extra_write_entities)
    if scope_entity is not None:
        reads.add(scope_entity)

    # Secondary user entity read if spec references user/payment/gift-card atoms
    needs_user = any(
        a.startswith("user_") or a.startswith("payment_method") or a.startswith("gift_card")
        for a in support_atoms
    )
    if needs_user:
        uid = option.known_arguments.get("user_id")
        if uid is None and scope_entity is not None:
            rec = (state_cache.get(scope_entity[0]) or {}).get(scope_entity[1])
            if isinstance(rec, Mapping):
                uid = rec.get("user_id")
        if uid is not None and str(uid).strip():
            reads.add(("users", str(uid)))

    transition_unspecified = False
    transition = option.predicted_transition
    if transition is None:
        if not option.no_state_mutation and not writes:
            transition_unspecified = True
    else:
        col = transition.get("collection")
        key_arg = transition.get("key_argument")
        updates = transition.get("field_updates") or {}
        if col and key_arg and updates:
            val = option.known_arguments.get(str(key_arg))
            if val is not None and str(val).strip():
                writes.add((str(col), str(val)))
            else:
                transition_unspecified = True

    return tuple(sorted(reads)), tuple(sorted(writes)), transition_unspecified


def _apply_option_transition(
    state_cache: Mapping[str, Any],
    option: ObligationOption,
    engine: AuthorizationClosureEngine,
) -> tuple[dict[str, Any] | None, tuple[str, ...], tuple[str, ...], str | None]:
    """Apply predicted_transition to a shallow-copied record."""
    transition = option.predicted_transition
    if transition is None:
        if option.no_state_mutation:
            return copy.deepcopy(dict(state_cache)), (), (), None
        return None, (), (), "mutating_transition_unspecified"
    collection_name = str(transition.get("collection", ""))
    key_arg = str(transition.get("key_argument", ""))
    if key_arg not in option.known_arguments:
        return None, (), (), "missing_transition_key_argument"
    collection = state_cache.get(collection_name)
    if not isinstance(collection, Mapping):
        return None, (), (), "missing_transition_collection"
    record_key = str(option.known_arguments[key_arg])
    record = collection.get(record_key)
    if not isinstance(record, Mapping):
        return None, (), (), "missing_transition_record"
    updates = transition.get("field_updates") or {}
    if not isinstance(updates, Mapping) or not updates:
        return copy.deepcopy(dict(state_cache)), (), (), None
    projected = copy.deepcopy(dict(record))
    touched: list[str] = []
    symbolic: list[str] = []
    for field_name, expr in updates.items():
        if not isinstance(expr, Mapping):
            return None, (), (), "invalid_transition_expression"
        if "const" in expr and len(expr) == 1:
            projected[str(field_name)] = copy.deepcopy(expr["const"])
            touched.append(str(field_name))
        elif "atom" in expr and len(expr) == 1:
            atom_name = str(expr["atom"])
            binding = engine.bindings.get(atom_name)
            if binding is not None and binding.active:
                projected[str(field_name)] = copy.deepcopy(binding.value)
            elif atom_name in option.known_arguments:
                projected[str(field_name)] = copy.deepcopy(option.known_arguments[atom_name])
            else:
                projected[str(field_name)] = {"__acg_symbolic_unknown__": atom_name}
                symbolic.append(str(field_name))
            touched.append(str(field_name))
        else:
            return None, (), (), "unsupported_transition_expression"
    updated = {k: (dict(v) if k == collection_name else v) for k, v in state_cache.items()}
    updated[collection_name][record_key] = projected
    return updated, tuple(sorted(touched)), tuple(sorted(symbolic)), None


def _probe_option(
    option: ObligationOption,
    state_cache: Mapping[str, Any],
    witness_projector: WitnessProjector,
    *,
    incremental_derivation: bool,
    counters: WorkCounters,
    atom_scope_resolver: AtomScopeResolver = default_atom_scope_resolver,
) -> tuple[ProbeSummary, AuthorizationClosureEngine]:
    """Run partial policy evaluation for an option without mutating live authority."""
    counters.policy_probes += 1
    engine = AuthorizationClosureEngine(
        option.effect_spec,
        incremental_derivation=incremental_derivation,
    )
    projected = dict(witness_projector(option, state_cache))
    if projected:
        engine.ingest_event(
            {
                "event_type": "witness",
                "fields": copy.deepcopy(projected),
                "evidence_ids": [f"probe:{option.option_id}"],
            }
        )
    if option.known_arguments:
        engine.ingest_event(
            {
                "event_type": "proposal",
                "fields": copy.deepcopy(option.known_arguments),
                "evidence_ids": [f"proposal:{option.option_id}"],
            }
        )
    counters.derivation_evals += engine.derivation_eval_count
    rows = engine.evaluate_policies_partial(option.schema_id, option.known_arguments)
    scope_entity = _option_scope_entity(option)
    policy_states: dict[str, str] = {}
    policy_atoms: dict[str, tuple[str, ...]] = {}
    support_atoms: set[str] = set()
    missing_scoped: set[str] = set()
    for row in rows:
        pid = str(row["policy_id"])
        st = str(row["state"])
        atoms = tuple(row["atoms"])
        policy_states[pid] = st
        policy_atoms[pid] = atoms
        support_atoms.update(atoms)
        if st == UNKNOWN:
            for atom in atoms:
                b = engine.bindings.get(atom)
                if b is None or not b.active:
                    missing_scoped.add(
                        atom_scope_resolver(option, atom, scope_entity, state_cache)
                    )
    for atom in list(support_atoms):
        rule = engine.rules_by_output.get(atom)
        if rule is not None:
            support_atoms.update(expression_atoms(rule["expression"]))

    support_tuple = tuple(sorted(support_atoms))
    read_entities, write_entities, trans_unspec = _option_read_write_entities(
        option, scope_entity, support_tuple, state_cache
    )
    summary = ProbeSummary(
        obligation_id="",
        option_id=option.option_id,
        policy_states=policy_states,
        policy_atoms=policy_atoms,
        support_atoms=support_tuple,
        missing_atoms=tuple(sorted(missing_scoped)),
        scope_entity=scope_entity,
        read_entities=read_entities,
        write_entities=write_entities,
        transition_unspecified=trans_unspec,
    )
    return summary, engine


def _footprint_entities(opt: ObligationOption, collections: list[str]) -> set[tuple[str, str]]:
    """Expand audited collection paths to entity-scoped pairs when bound to a concrete parameterized resource."""
    entities: set[tuple[str, str]] = set()
    for col in collections:
        if (
            col == opt.scope_collection
            and opt.scope_key is not None
            and opt.scope_key != "*"
            and "{" in col
        ):
            entities.add((col, str(opt.scope_key)))
        else:
            entities.add((col, "*"))
    return entities


def _entities_disjoint(left: set[tuple[str, str]], right: set[tuple[str, str]]) -> bool:
    for col_l, key_l in left:
        for col_r, key_r in right:
            if col_l == col_r:
                if key_l == key_r or key_l == "*" or key_r == "*":
                    return False
            else:
                # A collection query and its item/subresource endpoints can
                # observe the same data. Different endpoint-local IDs cannot
                # prove independence across those representations.
                left_parts = col_l.strip("/").split("/")
                right_parts = col_r.strip("/").split("/")
                if all(a == b or (a.startswith("{") and a.endswith("}"))
                       or (b.startswith("{") and b.endswith("}"))
                       for a, b in zip(left_parts, right_parts)):
                    return False
    return True


def _classify_pair_impact(
    actor_ob: Obligation,
    actor_opt: ObligationOption,
    actor_probe: ProbeSummary,
    actor_engine: AuthorizationClosureEngine,
    target_ob: Obligation,
    target_opt: ObligationOption,
    target_before: ProbeSummary,
    state_cache: Mapping[str, Any],
    witness_projector: WitnessProjector,
    transition_model: DomainTransitionModel,
    *,
    incremental_derivation: bool,
    counters: WorkCounters,
    atom_scope_resolver: AtomScopeResolver = default_atom_scope_resolver,
) -> ImpactEdge:
    """Classify the effect of executing actor_opt on pending target_opt."""
    counters.impact_pair_checks += 1

    if actor_opt.no_state_mutation and not actor_probe.write_entities:
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_NONE,
            reason="declared_no_state_mutation",
        )

    if (target_ob.obligation_id in actor_opt.execution_after
            or actor_ob.obligation_id in target_opt.execution_after):
        return ImpactEdge(actor_id=actor_ob.obligation_id, target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id, target_option_id=target_opt.option_id,
            impact_type=IMPACT_NONE, reason='explicit_receipt_order_requires_post_execution_revalidation')
    # Audited collection contracts distinguish effects from observation scopes.
    # Complete footprints prove noninterference only; they do not invent new state.
    footprint = actor_opt.dependency_footprint
    target_footprint = target_opt.dependency_footprint
    if footprint is not None and target_footprint is not None:
        writes = _footprint_entities(actor_opt, footprint['writes'])
        reads = _footprint_entities(target_opt, target_footprint['reads']) | set(target_opt.extra_read_entities)
        if _entities_disjoint(writes, reads):
            return ImpactEdge(actor_id=actor_ob.obligation_id, target_id=target_ob.obligation_id,
                actor_option_id=actor_opt.option_id, target_option_id=target_opt.option_id,
                impact_type=IMPACT_NONE, reason='audited_complete_footprints_disjoint')
    if actor_probe.transition_unspecified and actor_opt.strict_unknown_effects:
        return ImpactEdge(actor_id=actor_ob.obligation_id, target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id, target_option_id=target_opt.option_id,
            impact_type=IMPACT_UNCERTAIN_THREAT, reason='unknown_effect_not_proven_independent')

    # Unspecified transition on a mutating tool: do NOT silently assume no impact!
    if actor_probe.transition_unspecified:
        actor_reads = set(actor_probe.read_entities)
        target_reads = set(target_before.read_entities)
        # Conservatively hold if scopes overlap OR either side is unscoped
        if not actor_reads or not target_reads or not actor_reads.isdisjoint(target_reads):
            return ImpactEdge(
                actor_id=actor_ob.obligation_id,
                target_id=target_ob.obligation_id,
                actor_option_id=actor_opt.option_id,
                target_option_id=target_opt.option_id,
                impact_type=IMPACT_UNCERTAIN_THREAT,
                reason="mutating_transition_unspecified_on_overlapping_scope",
            )
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_NONE,
            reason="disjoint_read_scopes_for_unspecified_transition",
        )

    # Write-set vs read-set overlap check (handles secondary shared entities like users/balances)
    actor_writes = set(actor_probe.write_entities)
    target_reads = set(target_before.read_entities)
    if actor_writes and target_reads and actor_writes.isdisjoint(target_reads):
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_NONE,
            reason="write_set_disjoint_from_target_read_set",
        )

    transitioned, touched_fields, symbolic_fields, err = _apply_option_transition(
        state_cache, actor_opt, actor_engine
    )
    if err is not None or transitioned is None:
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_UNCERTAIN_THREAT,
            reason=f"transition_uncertain:{err}",
        )

    before_witnesses = dict(witness_projector(target_opt, state_cache))
    after_witnesses = dict(witness_projector(target_opt, transitioned))
    witnesses_unchanged = canonical(before_witnesses) == canonical(after_witnesses)

    if symbolic_fields and witnesses_unchanged and set(touched_fields) == set(symbolic_fields):
        if target_opt.has_valid_approval:
            return ImpactEdge(
                actor_id=actor_ob.obligation_id,
                target_id=target_ob.obligation_id,
                actor_option_id=actor_opt.option_id,
                target_option_id=target_opt.option_id,
                impact_type=IMPACT_RECOVERABLE_REPAIR,
                reason="entity_record_updated_may_refresh_approval",
                repair_cost=target_opt.reconfirm_cost,
                touched_fields=touched_fields,
            )
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_NONE,
            reason="written_fields_outside_target_support",
            touched_fields=touched_fields,
        )

    if symbolic_fields and not witnesses_unchanged:
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_UNCERTAIN_THREAT,
            reason=f"target_depends_on_unknown_written_fields:{','.join(symbolic_fields)}",
            touched_fields=touched_fields,
        )

    target_after, _ = _probe_option(
        target_opt,
        transitioned,
        witness_projector,
        incremental_derivation=incremental_derivation,
        counters=counters,
        atom_scope_resolver=atom_scope_resolver,
    )

    newly_refuted: list[str] = []
    newly_unknown: list[str] = []
    for pid, after_state in target_after.policy_states.items():
        before_state = target_before.policy_states.get(pid, UNKNOWN)
        if after_state == REFUTED and before_state != REFUTED:
            newly_refuted.append(pid)
        elif after_state == UNKNOWN and before_state == SATISFIED:
            newly_unknown.append(pid)

    collection = str((actor_opt.predicted_transition or {}).get("collection", ""))
    key_arg = str((actor_opt.predicted_transition or {}).get("key_argument", ""))
    record_key = str(actor_opt.known_arguments.get(key_arg, ""))
    updated_record = (transitioned.get(collection) or {}).get(record_key, {})

    if newly_refuted:
        # Extract target equality guards from ONLY the newly refuted policies
        refuted_guards = _extract_policy_const_guards(
            target_opt.effect_spec, policy_ids=set(newly_refuted)
        )
        non_restorable = False
        has_uncertain_dynamic = False
        for field_name in touched_fields:
            new_val = updated_record.get(field_name)
            atom_candidates = {
                f"{collection[:-1]}_{field_name}" if collection.endswith("s") else f"{collection}_{field_name}",
                field_name,
            }
            req_vals: set[str] = set()
            for a_name in atom_candidates:
                req_vals.update(refuted_guards.get(a_name, ()))
            status = transition_model.recoverability_status(
                collection,
                field_name,
                new_val,
                required_const_values=req_vals or None,
            )
            if status == "non_restorable":
                non_restorable = True
                break
            if status == "restorable_dynamic":
                has_uncertain_dynamic = True

        if non_restorable:
            if target_ob.conditional:
                return ImpactEdge(
                    actor_id=actor_ob.obligation_id,
                    target_id=target_ob.obligation_id,
                    actor_option_id=actor_opt.option_id,
                    target_option_id=target_opt.option_id,
                    impact_type=IMPACT_UNCERTAIN_THREAT,
                    reason="conditional_target_would_be_permanently_closed",
                    affected_policies=tuple(sorted(newly_refuted)),
                    touched_fields=touched_fields,
                )
            return ImpactEdge(
                actor_id=actor_ob.obligation_id,
                target_id=target_ob.obligation_id,
                actor_option_id=actor_opt.option_id,
                target_option_id=target_opt.option_id,
                impact_type=IMPACT_HARD_CLOSURE,
                reason="permanent_policy_closure",
                affected_policies=tuple(sorted(newly_refuted)),
                touched_fields=touched_fields,
            )

        cost = target_opt.refresh_read_cost + (
            target_opt.reconfirm_cost if target_opt.has_valid_approval else 0.0
        )
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_RECOVERABLE_REPAIR,
            reason=(
                "spec_dynamic_writer_recoverable_refresh"
                if has_uncertain_dynamic
                else "spec_const_writer_recoverable_refresh"
            ),
            repair_cost=cost,
            affected_policies=tuple(sorted(newly_refuted)),
            touched_fields=touched_fields,
        )

    if newly_unknown:
        return ImpactEdge(
            actor_id=actor_ob.obligation_id,
            target_id=target_ob.obligation_id,
            actor_option_id=actor_opt.option_id,
            target_option_id=target_opt.option_id,
            impact_type=IMPACT_UNCERTAIN_THREAT,
            reason="post_transition_policy_unknown",
            affected_policies=tuple(sorted(newly_unknown)),
            touched_fields=touched_fields,
        )

    if touched_fields:
        before_record = (state_cache.get(collection) or {}).get(record_key, {})
        value_changed = any(
            canonical(before_record.get(f)) != canonical(updated_record.get(f))
            for f in touched_fields
        )
        if value_changed or target_opt.has_valid_approval:
            cost = (target_opt.refresh_read_cost if value_changed else 0.0) + (
                target_opt.reconfirm_cost if target_opt.has_valid_approval else 0.0
            )
            if cost > 0:
                return ImpactEdge(
                    actor_id=actor_ob.obligation_id,
                    target_id=target_ob.obligation_id,
                    actor_option_id=actor_opt.option_id,
                    target_option_id=target_opt.option_id,
                    impact_type=IMPACT_RECOVERABLE_REPAIR,
                    reason="entity_updated_invalidates_cached_evidence_or_approval",
                    repair_cost=cost,
                    touched_fields=touched_fields,
                )

    return ImpactEdge(
        actor_id=actor_ob.obligation_id,
        target_id=target_ob.obligation_id,
        actor_option_id=actor_opt.option_id,
        target_option_id=target_opt.option_id,
        impact_type=IMPACT_NONE,
        reason="no_policy_or_authority_impact",
    )


def compute_wcc(nodes: list[str], undirected_edges: list[tuple[str, str]]) -> list[tuple[str, ...]]:
    """Weakly connected components in deterministic sorted order."""
    adj: dict[str, set[str]] = {u: set() for u in nodes}
    for u, v in undirected_edges:
        if u in adj and v in adj and u != v:
            adj[u].add(v)
            adj[v].add(u)
    visited: set[str] = set()
    components: list[tuple[str, ...]] = []
    for u in sorted(nodes):
        if u in visited:
            continue
        comp: list[str] = []
        queue = deque([u])
        visited.add(u)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(tuple(sorted(comp)))
    return components


def tarjan_scc(
    nodes: tuple[str, ...],
    directed_edges: list[tuple[str, str]],
    counters: WorkCounters,
) -> list[tuple[str, ...]]:
    """Tarjan SCC over a component's directed hard-precedence edges."""
    node_set = set(nodes)
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in directed_edges:
        if u in node_set and v in node_set:
            adj[u].append(v)
    for u in adj:
        adj[u].sort()

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        counters.scc_nodes_visited += 1
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(tuple(sorted(comp)))

    for u in sorted(nodes):
        if u not in indices:
            strongconnect(u)
    return sccs


def _analyze_component_graph(
    comp_nodes: tuple[str, ...],
    hard_edges: list[tuple[str, str]],
    uncertain_holds: dict[str, set[str]],
    soft_penalties: dict[str, float],
    counters: WorkCounters,
) -> dict[str, Any]:
    """Run Tarjan SCC + Kahn zero-indegree check on one WCC component.

    Multi-node SCCs are NEVER placed into the ordering-unblocked frontier.
    """
    node_set = set(comp_nodes)
    comp_hard = [(u, v) for u, v in hard_edges if u in node_set and v in node_set]
    sccs = tarjan_scc(comp_nodes, comp_hard, counters)
    cyclic_sccs = [scc for scc in sccs if len(scc) >= 2]
    self_loops = {u for u, v in comp_hard if u == v}
    for u in sorted(self_loops):
        if not any(u in scc for scc in cyclic_sccs):
            cyclic_sccs.append((u,))
    cyclic_nodes = {u for scc in cyclic_sccs for u in scc}

    hard_preds: dict[str, set[str]] = {u: set() for u in comp_nodes}
    for u, v in comp_hard:
        if u != v:
            hard_preds[v].add(u)

    unblocked: list[str] = []
    deferred_hard: dict[str, tuple[str, ...]] = {}
    deferred_uncertain: dict[str, tuple[str, ...]] = {}

    for u in sorted(comp_nodes):
        if u in cyclic_nodes:
            continue
        if hard_preds[u]:
            deferred_hard[u] = tuple(sorted(hard_preds[u]))
            continue
        holds = uncertain_holds.get(u, set())
        if holds:
            deferred_uncertain[u] = tuple(sorted(holds))
            continue
        unblocked.append(u)

    unblocked.sort(key=lambda u: (soft_penalties.get(u, 0.0), u))
    return {
        "cyclic_sccs": tuple(sorted(cyclic_sccs)),
        "blocked_by_cycle": tuple(sorted(cyclic_nodes)),
        "unblocked": tuple(unblocked),
        "deferred_hard": deferred_hard,
        "deferred_uncertain": deferred_uncertain,
    }


def _enumerate_scc_option_assignments(
    scc_nodes: tuple[str, ...],
    obligations: Mapping[str, Obligation],
    current_idx: Mapping[str, int],
) -> list[dict[str, int]]:
    """Generate alternative option assignments for nodes in an SCC ordered by fewest switches."""
    varying = [
        oid for oid in sorted(scc_nodes) if len(obligations[oid].options) > 1
    ]
    if not varying:
        return []
    choices = [range(len(obligations[oid].options)) for oid in varying]
    candidates: list[tuple[int, tuple[int, ...], dict[str, int]]] = []
    base = tuple(current_idx[oid] for oid in varying)
    for combo in itertools.product(*choices):
        if combo == base:
            continue
        switches = sum(1 for a, b in zip(combo, base) if a != b)
        assignment = {oid: val for oid, val in zip(varying, combo)}
        candidates.append((switches, combo, assignment))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in candidates]


def _select_shared_read_full(
    missing_atoms: set[str],
    read_candidates: list[ReadCandidate],
    counters: WorkCounters,
) -> tuple[ReadCandidate | None, tuple[str, ...]]:
    """Weighted greedy set cover step over entity-scoped missing witness keys."""
    if not missing_atoms or not read_candidates:
        return None, ()
    best_read: ReadCandidate | None = None
    best_covered: tuple[str, ...] = ()
    best_score = (-1.0, 0, "")
    for read in read_candidates:
        counters.read_pair_scans += len(read.provides_atoms)
        covered = tuple(sorted(set(read.provides_atoms) & missing_atoms))
        if not covered:
            continue
        efficiency = len(covered) / max(read.cost, 1e-6)
        key = (efficiency, len(covered), read.read_id)
        if (
            best_read is None
            or key[0] > best_score[0]
            or (key[0] == best_score[0] and key[1] > best_score[1])
            or (key[0] == best_score[0] and key[1] == best_score[1] and read.read_id < best_read.read_id)
        ):
            best_read = read
            best_covered = covered
            best_score = key
    return best_read, best_covered


def _build_report_from_parts(
    active_ids: list[str],
    selected_options: dict[str, str],
    all_edges: list[ImpactEdge],
    comp_results: dict[tuple[str, ...], dict[str, Any]],
    resolved_switches: list[tuple[str, str, str]],
    cycle_combinations_tried: int,
    cycle_search_exhausted: bool,
    recommended_read: ReadCandidate | None,
    recommended_covered: tuple[str, ...],
) -> AnalysisReport:
    hard_edges: list[tuple[str, str]] = []
    soft_edges: list[tuple[str, str, float]] = []
    uncertain_map: dict[str, list[str]] = defaultdict(list)
    soft_penalties: dict[str, float] = {u: 0.0 for u in active_ids}

    for edge in all_edges:
        if edge.impact_type == IMPACT_HARD_CLOSURE:
            hard_edges.append((edge.target_id, edge.actor_id))
        elif edge.impact_type == IMPACT_RECOVERABLE_REPAIR:
            soft_edges.append((edge.actor_id, edge.target_id, edge.repair_cost))
            soft_penalties[edge.actor_id] = soft_penalties.get(edge.actor_id, 0.0) + edge.repair_cost
        elif edge.impact_type == IMPACT_UNCERTAIN_THREAT:
            uncertain_map[edge.actor_id].append(edge.target_id)

    hard_edges.sort()
    soft_edges.sort()
    wccs = tuple(sorted(comp_results.keys()))
    cyclic_sccs: list[tuple[str, ...]] = []
    unblocked: list[str] = []
    deferred_hard: dict[str, tuple[str, ...]] = {}
    deferred_uncertain: dict[str, tuple[str, ...]] = {}
    blocked_cycle: list[str] = []

    for comp in wccs:
        res = comp_results[comp]
        cyclic_sccs.extend(res["cyclic_sccs"])
        unblocked.extend(res["unblocked"])
        deferred_hard.update(res["deferred_hard"])
        deferred_uncertain.update(res["deferred_uncertain"])
        blocked_cycle.extend(res["blocked_by_cycle"])

    unblocked.sort(key=lambda u: (soft_penalties.get(u, 0.0), u))
    sorted_edges = tuple(
        sorted(all_edges, key=lambda e: (e.actor_id, e.target_id, e.impact_type))
    )
    return AnalysisReport(
        active_obligations=tuple(sorted(active_ids)),
        selected_options=dict(sorted(selected_options.items())),
        impact_edges=sorted_edges,
        hard_precedence_edges=tuple(hard_edges),
        soft_cost_edges=tuple(soft_edges),
        uncertainty_holds={k: tuple(sorted(v)) for k, v in sorted(uncertain_map.items())},
        wcc_components=wccs,
        cyclic_sccs=tuple(sorted(cyclic_sccs)),
        resolved_cycle_switches=tuple(resolved_switches),
        cycle_combinations_tried=cycle_combinations_tried,
        cycle_search_exhausted=cycle_search_exhausted,
        ordering_unblocked_frontier=tuple(unblocked),
        deferred_by_hard_order=dict(sorted(deferred_hard.items())),
        deferred_by_uncertainty=dict(sorted(deferred_uncertain.items())),
        blocked_by_cycle=tuple(sorted(blocked_cycle)),
        soft_penalties={k: round(v, 6) for k, v in sorted(soft_penalties.items())},
        recommended_read=recommended_read,
        recommended_read_covered=recommended_covered,
    )


class FullRecomputeDependencyPlanner:
    """Arm 2: Full-recomputation baseline of the exact same cross-obligation algorithm."""

    def __init__(
        self,
        recovery_manifest: Mapping[str, Any],
        witness_projector: WitnessProjector,
        effect_specs_by_tool: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        max_cycle_combinations: int = 32,
        atom_scope_resolver: AtomScopeResolver = default_atom_scope_resolver,
    ):
        self.transition_model = DomainTransitionModel(
            recovery_manifest, effect_specs_by_tool=effect_specs_by_tool
        )
        self.witness_projector = witness_projector
        self.max_cycle_combinations = max(0, int(max_cycle_combinations))
        self.atom_scope_resolver = atom_scope_resolver
        self.obligations: dict[str, Obligation] = {}
        self.state_cache: dict[str, Any] = {}
        self.read_candidates: list[ReadCandidate] = []
        self.counters = WorkCounters()

    def set_state(
        self,
        state_cache: Mapping[str, Any],
        obligations: list[Obligation],
        read_candidates: list[ReadCandidate] | None = None,
    ) -> AnalysisReport:
        self.state_cache = copy.deepcopy(dict(state_cache))
        self.obligations = {ob.obligation_id: ob for ob in obligations}
        if read_candidates is not None:
            self.read_candidates = list(read_candidates)
        return self.analyze()

    def apply_update(
        self,
        *,
        state_patches: Mapping[tuple[str, str], Mapping[str, Any] | None] | None = None,
        upsert_obligations: list[Obligation] | None = None,
        remove_obligation_ids: list[str] | None = None,
        read_candidates: list[ReadCandidate] | None = None,
    ) -> AnalysisReport:
        for (col, key), record in (state_patches or {}).items():
            if record is None:
                self.state_cache.setdefault(col, {}).pop(key, None)
            else:
                self.state_cache.setdefault(col, {})[key] = copy.deepcopy(dict(record))
        for ob in upsert_obligations or []:
            self.obligations[ob.obligation_id] = ob
        for oid in remove_obligation_ids or []:
            self.obligations.pop(oid, None)
        if read_candidates is not None:
            self.read_candidates = list(read_candidates)
        return self.analyze()

    def _run_assignment(
        self,
        active: dict[str, Obligation],
        chosen_idx: dict[str, int],
    ) -> tuple[
        dict[str, ProbeSummary],
        list[ImpactEdge],
        dict[tuple[str, ...], dict[str, Any]],
    ]:
        probes: dict[str, ProbeSummary] = {}
        engines: dict[str, AuthorizationClosureEngine] = {}
        for oid in sorted(active):
            opt = active[oid].options[chosen_idx[oid]]
            summary, eng = _probe_option(
                opt,
                self.state_cache,
                self.witness_projector,
                incremental_derivation=False,
                counters=self.counters,
                atom_scope_resolver=self.atom_scope_resolver,
            )
            probes[oid] = ProbeSummary(
                obligation_id=oid,
                option_id=summary.option_id,
                policy_states=summary.policy_states,
                policy_atoms=summary.policy_atoms,
                support_atoms=summary.support_atoms,
                missing_atoms=summary.missing_atoms,
                scope_entity=summary.scope_entity,
                read_entities=summary.read_entities,
                write_entities=summary.write_entities,
                transition_unspecified=summary.transition_unspecified,
            )
            engines[oid] = eng

        all_edges: list[ImpactEdge] = []
        active_ids = sorted(active)
        for actor_id in active_ids:
            actor_ob = active[actor_id]
            actor_opt = actor_ob.options[chosen_idx[actor_id]]
            for target_id in active_ids:
                if actor_id == target_id:
                    continue
                target_ob = active[target_id]
                target_opt = target_ob.options[chosen_idx[target_id]]
                edge = _classify_pair_impact(
                    actor_ob,
                    actor_opt,
                    probes[actor_id],
                    engines[actor_id],
                    target_ob,
                    target_opt,
                    probes[target_id],
                    self.state_cache,
                    self.witness_projector,
                    self.transition_model,
                    incremental_derivation=False,
                    counters=self.counters,
                    atom_scope_resolver=self.atom_scope_resolver,
                )
                if edge.impact_type != IMPACT_NONE:
                    all_edges.append(edge)

        undirected = [(e.actor_id, e.target_id) for e in all_edges]
        wccs = compute_wcc(active_ids, undirected)
        hard_edges = [
            (e.target_id, e.actor_id)
            for e in all_edges
            if e.impact_type == IMPACT_HARD_CLOSURE
        ]
        uncertain_holds: dict[str, set[str]] = defaultdict(set)
        soft_penalties: dict[str, float] = {u: 0.0 for u in active_ids}
        for e in all_edges:
            if e.impact_type == IMPACT_UNCERTAIN_THREAT:
                uncertain_holds[e.actor_id].add(e.target_id)
            elif e.impact_type == IMPACT_RECOVERABLE_REPAIR:
                soft_penalties[e.actor_id] += e.repair_cost

        comp_results: dict[tuple[str, ...], dict[str, Any]] = {}
        for comp in wccs:
            comp_results[comp] = _analyze_component_graph(
                comp, hard_edges, uncertain_holds, soft_penalties, self.counters
            )
        return probes, all_edges, comp_results

    def analyze(self) -> AnalysisReport:
        t0 = time.perf_counter()
        active = {
            oid: ob
            for oid, ob in self.obligations.items()
            if ob.status == "pending" and ob.options
        }
        chosen_idx = {oid: 0 for oid in sorted(active)}
        resolved_switches: list[tuple[str, str, str]] = []
        combinations_tried = 0
        search_exhausted = True

        probes, all_edges, comp_results = self._run_assignment(active, chosen_idx)

        # Bounded combinatorial backtracking over same-goal options within each cyclic SCC
        while True:
            cyclic_sccs = sorted(
                scc for res in comp_results.values() for scc in res["cyclic_sccs"]
            )
            if not cyclic_sccs:
                break
            cur_cycle_count = len(cyclic_sccs)
            switched = False
            for scc in cyclic_sccs:
                assignments = _enumerate_scc_option_assignments(scc, active, chosen_idx)
                for partial_assign in assignments:
                    if combinations_tried >= self.max_cycle_combinations:
                        search_exhausted = False
                        break
                    combinations_tried += 1
                    trial_idx = dict(chosen_idx)
                    trial_idx.update(partial_assign)
                    t_probes, t_edges, t_comps = self._run_assignment(active, trial_idx)
                    new_cycle_count = sum(len(r["cyclic_sccs"]) for r in t_comps.values())
                    if new_cycle_count < cur_cycle_count:
                        for oid, new_i in sorted(partial_assign.items()):
                            old_i = chosen_idx[oid]
                            if new_i != old_i:
                                resolved_switches.append(
                                    (
                                        oid,
                                        active[oid].options[old_i].option_id,
                                        active[oid].options[new_i].option_id,
                                    )
                                )
                        chosen_idx = trial_idx
                        probes, all_edges, comp_results = t_probes, t_edges, t_comps
                        switched = True
                        break
                if switched or not search_exhausted:
                    break
            if not switched:
                break

        missing_atoms: set[str] = set()
        for summary in probes.values():
            missing_atoms.update(summary.missing_atoms)
        rec_read, rec_covered = _select_shared_read_full(
            missing_atoms, self.read_candidates, self.counters
        )
        selected_options = {
            oid: active[oid].options[chosen_idx[oid]].option_id for oid in active
        }
        report = _build_report_from_parts(
            sorted(active),
            selected_options,
            all_edges,
            comp_results,
            resolved_switches,
            combinations_tried,
            search_exhausted,
            rec_read,
            rec_covered,
        )
        self.counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        return report


class PersistentIncrementalDependencyPlanner:
    """Arm 3: Persistent read/write dependency indices & localized incremental update.

    Produces outputs strictly identical to ``FullRecomputeDependencyPlanner``.
    """

    def __init__(
        self,
        recovery_manifest: Mapping[str, Any],
        witness_projector: WitnessProjector,
        effect_specs_by_tool: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        max_cycle_combinations: int = 32,
        atom_scope_resolver: AtomScopeResolver = default_atom_scope_resolver,
    ):
        self.transition_model = DomainTransitionModel(
            recovery_manifest, effect_specs_by_tool=effect_specs_by_tool
        )
        self.witness_projector = witness_projector
        self.max_cycle_combinations = max(0, int(max_cycle_combinations))
        self.atom_scope_resolver = atom_scope_resolver
        self.obligations: dict[str, Obligation] = {}
        self.state_cache: dict[str, Any] = {}
        self.read_candidates: list[ReadCandidate] = []
        self.counters = WorkCounters()

        # Persistent read/write entity indices
        self._chosen_idx: dict[str, int] = {}
        self._probes: dict[str, ProbeSummary] = {}
        self._engines: dict[str, AuthorizationClosureEngine] = {}
        self._entity_readers: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._entity_writers: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._unscoped_readers: set[str] = set()
        self._unspecified_writers: set[str] = set()
        self._edge_table: dict[tuple[str, str], ImpactEdge] = {}
        self._comp_results: dict[tuple[str, ...], dict[str, Any]] = {}
        self._node_to_comp: dict[str, tuple[str, ...]] = {}

        # Entity-scoped bipartite inverted index for shared reads
        self._atom_to_reads: dict[str, list[int]] = defaultdict(list)
        self._missing_atom_counts: dict[str, int] = defaultdict(int)
        self._read_cover_counts: list[int] = []
        self._read_index_built: bool = False

    def _rebuild_read_index(self) -> None:
        self._atom_to_reads.clear()
        for idx, read in enumerate(self.read_candidates):
            for atom in set(read.provides_atoms):
                self._atom_to_reads[atom].append(idx)
        self._read_cover_counts = [0] * len(self.read_candidates)
        for atom, cnt in self._missing_atom_counts.items():
            if cnt > 0:
                for idx in self._atom_to_reads.get(atom, ()):
                    self._read_cover_counts[idx] += 1
                    self.counters.read_pair_scans += 1
        self._read_index_built = True

    def _update_missing_atoms(self, old_missing: tuple[str, ...], new_missing: tuple[str, ...]) -> None:
        old_set = set(old_missing)
        new_set = set(new_missing)
        for atom in old_set - new_set:
            prev = self._missing_atom_counts.get(atom, 0)
            if prev > 0:
                self._missing_atom_counts[atom] = prev - 1
                if prev == 1 and self._read_index_built:
                    for idx in self._atom_to_reads.get(atom, ()):
                        self._read_cover_counts[idx] -= 1
                        self.counters.read_pair_scans += 1
        for atom in new_set - old_set:
            prev = self._missing_atom_counts.get(atom, 0)
            self._missing_atom_counts[atom] = prev + 1
            if prev == 0 and self._read_index_built:
                for idx in self._atom_to_reads.get(atom, ()):
                    self._read_cover_counts[idx] += 1
                    self.counters.read_pair_scans += 1

    def _select_shared_read_incremental(self) -> tuple[ReadCandidate | None, tuple[str, ...]]:
        if not self._read_index_built:
            self._rebuild_read_index()
        active_missing = {a for a, c in self._missing_atom_counts.items() if c > 0}
        if not active_missing or not self.read_candidates:
            return None, ()
        best_idx: int | None = None
        best_score = (-1.0, 0)
        for idx, cov_count in enumerate(self._read_cover_counts):
            if cov_count <= 0:
                continue
            read = self.read_candidates[idx]
            efficiency = cov_count / max(read.cost, 1e-6)
            if (
                best_idx is None
                or efficiency > best_score[0]
                or (efficiency == best_score[0] and cov_count > best_score[1])
                or (
                    efficiency == best_score[0]
                    and cov_count == best_score[1]
                    and read.read_id < self.read_candidates[best_idx].read_id
                )
            ):
                best_idx = idx
                best_score = (efficiency, cov_count)
        if best_idx is None:
            return None, ()
        best_read = self.read_candidates[best_idx]
        covered = tuple(sorted(set(best_read.provides_atoms) & active_missing))
        return best_read, covered

    def _remove_probe_from_entity_indices(self, oid: str, probe: ProbeSummary) -> None:
        for ent in probe.read_entities:
            self._entity_readers[ent].discard(oid)
            if not self._entity_readers[ent]:
                del self._entity_readers[ent]
        if not probe.read_entities:
            self._unscoped_readers.discard(oid)
        for ent in probe.write_entities:
            self._entity_writers[ent].discard(oid)
            if not self._entity_writers[ent]:
                del self._entity_writers[ent]
        if probe.transition_unspecified:
            self._unspecified_writers.discard(oid)

    def _add_probe_to_entity_indices(self, oid: str, probe: ProbeSummary) -> None:
        for ent in probe.read_entities:
            self._entity_readers[ent].add(oid)
        if not probe.read_entities:
            self._unscoped_readers.add(oid)
        for ent in probe.write_entities:
            self._entity_writers[ent].add(oid)
        if probe.transition_unspecified:
            self._unspecified_writers.add(oid)

    def _unregister_obligation_index(self, oid: str) -> None:
        old_probe = self._probes.pop(oid, None)
        self._engines.pop(oid, None)
        if old_probe is not None:
            self._update_missing_atoms(old_probe.missing_atoms, ())
            self._remove_probe_from_entity_indices(oid, old_probe)
        for pair in [p for p in self._edge_table if p[0] == oid or p[1] == oid]:
            del self._edge_table[pair]

    def _probe_and_index(self, oid: str) -> None:
        ob = self.obligations[oid]
        idx = self._chosen_idx.get(oid, 0)
        opt = ob.options[idx]
        old_probe = self._probes.get(oid)
        old_missing = old_probe.missing_atoms if old_probe is not None else ()
        if old_probe is not None:
            self._remove_probe_from_entity_indices(oid, old_probe)

        summary, eng = _probe_option(
            opt,
            self.state_cache,
            self.witness_projector,
            incremental_derivation=True,
            counters=self.counters,
            atom_scope_resolver=self.atom_scope_resolver,
        )
        summary = ProbeSummary(
            obligation_id=oid,
            option_id=summary.option_id,
            policy_states=summary.policy_states,
            policy_atoms=summary.policy_atoms,
            support_atoms=summary.support_atoms,
            missing_atoms=summary.missing_atoms,
            scope_entity=summary.scope_entity,
            read_entities=summary.read_entities,
            write_entities=summary.write_entities,
            transition_unspecified=summary.transition_unspecified,
        )
        self._probes[oid] = summary
        self._engines[oid] = eng
        self._update_missing_atoms(old_missing, summary.missing_atoms)
        self._add_probe_to_entity_indices(oid, summary)

    def _potential_targets_of(self, actor_id: str) -> set[str]:
        probe = self._probes[actor_id]
        opt = self.obligations[actor_id].options[self._chosen_idx[actor_id]]
        targets: set[str] = set()
        if probe.transition_unspecified:
            if not probe.read_entities or opt.strict_unknown_effects:
                targets.update(self._probes.keys())
            else:
                targets.update(self._unscoped_readers)
                for ent in probe.read_entities:
                    targets.update(self._entity_readers.get(ent, ()))
        else:
            if probe.write_entities:
                targets.update(self._unscoped_readers)
                for ent in probe.write_entities:
                    targets.update(self._entity_readers.get(ent, ()))
        targets.discard(actor_id)
        return targets

    def _potential_actors_for(self, target_id: str) -> set[str]:
        probe = self._probes[target_id]
        actors: set[str] = set(self._unspecified_writers)
        if not probe.read_entities:
            actors.update(self._probes.keys())
        else:
            for ent in probe.read_entities:
                actors.update(self._entity_writers.get(ent, ()))
        actors.discard(target_id)
        return actors

    def _recompute_edges_for(self, dirty_oids: set[str]) -> set[str]:
        """Recompute only incident impact edges whose write/read sets can overlap."""
        active_ids = set(self._probes.keys())
        affected_nodes: set[str] = set(dirty_oids)
        checked_pairs: set[tuple[str, str]] = set()

        for oid in sorted(dirty_oids):
            if oid not in active_ids:
                continue
            pot_targets = self._potential_targets_of(oid)
            pot_actors = self._potential_actors_for(oid)

            for pair in list(self._edge_table.keys()):
                if pair[0] == oid:
                    affected_nodes.add(pair[1])
                    if pair[1] not in pot_targets:
                        del self._edge_table[pair]
                elif pair[1] == oid:
                    affected_nodes.add(pair[0])
                    if pair[0] not in pot_actors:
                        del self._edge_table[pair]

            pairs_to_check = [(oid, t) for t in sorted(pot_targets)] + [
                (a, oid) for a in sorted(pot_actors)
            ]
            for actor_id, target_id in pairs_to_check:
                if (actor_id, target_id) in checked_pairs:
                    continue
                checked_pairs.add((actor_id, target_id))
                actor_ob = self.obligations[actor_id]
                target_ob = self.obligations[target_id]
                actor_opt = actor_ob.options[self._chosen_idx[actor_id]]
                target_opt = target_ob.options[self._chosen_idx[target_id]]
                edge = _classify_pair_impact(
                    actor_ob,
                    actor_opt,
                    self._probes[actor_id],
                    self._engines[actor_id],
                    target_ob,
                    target_opt,
                    self._probes[target_id],
                    self.state_cache,
                    self.witness_projector,
                    self.transition_model,
                    incremental_derivation=True,
                    counters=self.counters,
                    atom_scope_resolver=self.atom_scope_resolver,
                )
                if edge.impact_type == IMPACT_NONE:
                    self._edge_table.pop((actor_id, target_id), None)
                else:
                    self._edge_table[(actor_id, target_id)] = edge
                    affected_nodes.add(actor_id)
                    affected_nodes.add(target_id)
        return affected_nodes & active_ids

    def _update_components(self, affected_nodes: set[str]) -> None:
        active_ids = set(self._probes.keys())
        recompute_pool: set[str] = set(affected_nodes) & active_ids
        stale_comps: list[tuple[str, ...]] = []
        for comp in list(self._comp_results.keys()):
            comp_set = set(comp)
            if (comp_set & affected_nodes) or not comp_set.issubset(active_ids):
                stale_comps.append(comp)
                recompute_pool.update(comp_set & active_ids)
        for comp in stale_comps:
            self._comp_results.pop(comp, None)
            for u in comp:
                self._node_to_comp.pop(u, None)

        for u in active_ids:
            if u not in self._node_to_comp:
                recompute_pool.add(u)

        if not recompute_pool:
            return

        expanded = set(recompute_pool)
        changed = True
        while changed:
            changed = False
            for (u, v) in self._edge_table:
                if u in expanded and v not in expanded and v in active_ids:
                    expanded.add(v)
                    changed = True
                elif v in expanded and u not in expanded and u in active_ids:
                    expanded.add(u)
                    changed = True
            for u in list(expanded):
                old_c = self._node_to_comp.get(u)
                if old_c is not None:
                    self._comp_results.pop(old_c, None)
                    for member in old_c:
                        self._node_to_comp.pop(member, None)
                        if member in active_ids and member not in expanded:
                            expanded.add(member)
                            changed = True

        pool_edges = [
            e for e in self._edge_table.values() if e.actor_id in expanded and e.target_id in expanded
        ]
        new_wccs = compute_wcc(sorted(expanded), [(e.actor_id, e.target_id) for e in pool_edges])
        hard_edges = [
            (e.target_id, e.actor_id) for e in pool_edges if e.impact_type == IMPACT_HARD_CLOSURE
        ]
        uncertain_holds: dict[str, set[str]] = defaultdict(set)
        soft_penalties: dict[str, float] = {u: 0.0 for u in expanded}
        for e in pool_edges:
            if e.impact_type == IMPACT_UNCERTAIN_THREAT:
                uncertain_holds[e.actor_id].add(e.target_id)
            elif e.impact_type == IMPACT_RECOVERABLE_REPAIR:
                soft_penalties[e.actor_id] += e.repair_cost

        for comp in new_wccs:
            self._comp_results[comp] = _analyze_component_graph(
                comp, hard_edges, uncertain_holds, soft_penalties, self.counters
            )
            for u in comp:
                self._node_to_comp[u] = comp

    def _snapshot_for_rollback(self, oids: set[str]) -> dict[str, Any]:
        return {
            "chosen": {u: self._chosen_idx[u] for u in oids},
            "probes": {u: self._probes[u] for u in oids},
            "engines": {u: self._engines[u] for u in oids},
            "edges": dict(self._edge_table),
            "comps": dict(self._comp_results),
            "n2c": dict(self._node_to_comp),
        }

    def _restore_snapshot(self, snap: Mapping[str, Any]) -> None:
        for oid, old_probe in snap["probes"].items():
            cur_probe = self._probes.get(oid)
            if cur_probe is not None:
                self._remove_probe_from_entity_indices(oid, cur_probe)
                self._update_missing_atoms(cur_probe.missing_atoms, old_probe.missing_atoms)
            self._probes[oid] = old_probe
            self._add_probe_to_entity_indices(oid, old_probe)
            self._engines[oid] = snap["engines"][oid]
            self._chosen_idx[oid] = snap["chosen"][oid]
        self._edge_table = dict(snap["edges"])
        self._comp_results = dict(snap["comps"])
        self._node_to_comp = dict(snap["n2c"])

    def _resolve_cycles_incremental(self) -> tuple[list[tuple[str, str, str]], int, bool]:
        resolved_switches: list[tuple[str, str, str]] = []
        combinations_tried = 0
        search_exhausted = True

        while True:
            cyclic_sccs = sorted(
                scc for res in self._comp_results.values() for scc in res["cyclic_sccs"]
            )
            if not cyclic_sccs:
                break
            cur_cycle_count = len(cyclic_sccs)
            switched = False
            for scc in cyclic_sccs:
                assignments = _enumerate_scc_option_assignments(
                    scc, self.obligations, self._chosen_idx
                )
                for partial_assign in assignments:
                    if combinations_tried >= self.max_cycle_combinations:
                        search_exhausted = False
                        break
                    combinations_tried += 1
                    changed_oids = set(partial_assign.keys())
                    snap = self._snapshot_for_rollback(changed_oids)
                    for oid, new_i in partial_assign.items():
                        self._chosen_idx[oid] = new_i
                        self._probe_and_index(oid)
                    aff = self._recompute_edges_for(changed_oids)
                    self._update_components(aff)
                    new_cycle_count = sum(
                        len(r["cyclic_sccs"]) for r in self._comp_results.values()
                    )
                    if new_cycle_count < cur_cycle_count:
                        for oid, new_i in sorted(partial_assign.items()):
                            old_i = snap["chosen"][oid]
                            if new_i != old_i:
                                resolved_switches.append(
                                    (
                                        oid,
                                        self.obligations[oid].options[old_i].option_id,
                                        self.obligations[oid].options[new_i].option_id,
                                    )
                                )
                        switched = True
                        break
                    self._restore_snapshot(snap)
                if switched or not search_exhausted:
                    break
            if not switched:
                break

        return resolved_switches, combinations_tried, search_exhausted

    def set_state(
        self,
        state_cache: Mapping[str, Any],
        obligations: list[Obligation],
        read_candidates: list[ReadCandidate] | None = None,
    ) -> AnalysisReport:
        t0 = time.perf_counter()
        self.state_cache = copy.deepcopy(dict(state_cache))
        self.obligations = {ob.obligation_id: ob for ob in obligations}
        self._chosen_idx.clear()
        self._probes.clear()
        self._engines.clear()
        self._entity_readers.clear()
        self._entity_writers.clear()
        self._unscoped_readers.clear()
        self._unspecified_writers.clear()
        self._edge_table.clear()
        self._comp_results.clear()
        self._node_to_comp.clear()
        self._missing_atom_counts.clear()
        self._read_index_built = False
        if read_candidates is not None:
            self.read_candidates = list(read_candidates)

        active_ids = sorted(
            oid
            for oid, ob in self.obligations.items()
            if ob.status == "pending" and ob.options
        )
        for oid in active_ids:
            self._chosen_idx[oid] = 0
            self._probe_and_index(oid)
        affected = self._recompute_edges_for(set(active_ids))
        self._update_components(affected)
        switches, tried, exhausted = self._resolve_cycles_incremental()
        rec_read, rec_covered = self._select_shared_read_incremental()
        selected_options = {
            oid: self.obligations[oid].options[self._chosen_idx[oid]].option_id
            for oid in active_ids
        }
        report = _build_report_from_parts(
            active_ids,
            selected_options,
            list(self._edge_table.values()),
            self._comp_results,
            switches,
            tried,
            exhausted,
            rec_read,
            rec_covered,
        )
        self.counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        return report

    def apply_update(
        self,
        *,
        state_patches: Mapping[tuple[str, str], Mapping[str, Any] | None] | None = None,
        upsert_obligations: list[Obligation] | None = None,
        remove_obligation_ids: list[str] | None = None,
        read_candidates: list[ReadCandidate] | None = None,
    ) -> AnalysisReport:
        t0 = time.perf_counter()
        dirty_oids: set[str] = set()
        affected_nodes: set[str] = set()

        for (col, key), record in (state_patches or {}).items():
            if record is None:
                self.state_cache.setdefault(col, {}).pop(key, None)
            else:
                self.state_cache.setdefault(col, {})[key] = copy.deepcopy(dict(record))
            dirty_oids.update(self._entity_readers.get((col, key), ()))
            dirty_oids.update(self._entity_writers.get((col, key), ()))
            dirty_oids.update(self._unscoped_readers)
            dirty_oids.update(self._unspecified_writers)

        for oid in remove_obligation_ids or []:
            self.obligations.pop(oid, None)
            self._chosen_idx.pop(oid, None)
            for pair in list(self._edge_table.keys()):
                if pair[0] == oid:
                    affected_nodes.add(pair[1])
                elif pair[1] == oid:
                    affected_nodes.add(pair[0])
            self._unregister_obligation_index(oid)

        for ob in upsert_obligations or []:
            oid = ob.obligation_id
            self.obligations[oid] = ob
            if ob.status != "pending" or not ob.options:
                self._chosen_idx.pop(oid, None)
                for pair in list(self._edge_table.keys()):
                    if pair[0] == oid:
                        affected_nodes.add(pair[1])
                    elif pair[1] == oid:
                        affected_nodes.add(pair[0])
                self._unregister_obligation_index(oid)
            else:
                self._chosen_idx[oid] = 0
                dirty_oids.add(oid)

        if read_candidates is not None:
            self.read_candidates = list(read_candidates)
            self._read_index_built = False

        # Reset previously switched options on affected components so incremental matches
        # stateless full recomputation from default option index 0 on dirty components.
        active_dirty = {
            oid
            for oid in dirty_oids
            if oid in self.obligations
            and self.obligations[oid].status == "pending"
            and self.obligations[oid].options
        }
        for oid in list(active_dirty):
            comp = self._node_to_comp.get(oid)
            if comp is not None:
                for member in comp:
                    if member in self._chosen_idx and self._chosen_idx[member] != 0:
                        self._chosen_idx[member] = 0
                        active_dirty.add(member)

        for oid in sorted(active_dirty):
            self._probe_and_index(oid)

        affected_nodes.update(self._recompute_edges_for(active_dirty))
        self._update_components(affected_nodes)
        switches, tried, exhausted = self._resolve_cycles_incremental()

        rec_read, rec_covered = self._select_shared_read_incremental()
        active_ids = sorted(self._probes.keys())
        selected_options = {
            oid: self.obligations[oid].options[self._chosen_idx[oid]].option_id
            for oid in active_ids
        }
        report = _build_report_from_parts(
            active_ids,
            selected_options,
            list(self._edge_table.values()),
            self._comp_results,
            switches,
            tried,
            exhausted,
            rec_read,
            rec_covered,
        )
        self.counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        return report
