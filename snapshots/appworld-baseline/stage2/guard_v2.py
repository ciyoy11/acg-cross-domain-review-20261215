"""Stage 2 Unified Guard (Strictly Sound & Cleaned): raw, vanilla_fva, orig_acg, and acg_graph.

Strict integrity guarantees:
1. Sound dependency binding: NEVER silently drops cross-app reads by lexical/app-name heuristics.
   - When declarative dependency support_keys (e.g., from domain spec Lambda) are provided,
     binds strictly to those declared dependency atoms.
   - Otherwise conservatively binds to all observed business read queries (excluding only
     immutable api_docs.* documentation queries only).
2. NO blind auto-reconfirm after self-writes: any change in a bound observation strictly
   invalidates the grant and requires re-confirmation until verified by actual evidence.
3. NO hardcoded shopping/API-name ordering blocks (e.g., never blocks clear_cart after add_to_cart).
4. Strict idempotency check (has_valid_grant): ONLY reuses active, unrevoked, unspent,
   non-stale authorizations; never replenishes budget or revives expired/revoked grants.
5. Incremental topological derivation (AuthorizationClosureEngine(..., incremental_derivation=True))
   eliminates full spec recompilation overhead without changing authorization semantics.
6. Entity provenance slice (acg_graph, toggleable) surfaces matching observed entity records
   alongside complete observed_queries without deleting evidence or steering the simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PARENT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_ACG_SRC = (
    _PARENT_DIR / "ACG-scope-emptyfix-20261209" / "src"
    if (_PARENT_DIR / "ACG-scope-emptyfix-20261209" / "src").exists()
    else _PARENT_DIR / "Authorization-Closure-Graphs-review" / "src"
)
_UNIFIED_SRC = _PARENT_DIR / "ACG-unified-20261209" / "src"
REPO_SRC = Path(os.environ.get("ACG_REPO_SRC", str(_UNIFIED_SRC if _UNIFIED_SRC.exists() else _DEFAULT_ACG_SRC)))
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from acg.core import AUTHORIZE, AuthorizationClosureEngine, EffectRequest, expression_atoms

_IGNORED_ARGS = {
    "access_token",
    "file_system_access_token",
    "page_index",
    "page_limit",
    "sort_by",
    "query",
    "overwrite",
    "recursive",
    "allow_if_exists",
}

_METADATA_APPS = frozenset({"api_docs"})


def real_counter() -> float:
    try:
        from freezegun.api import real_perf_counter
        return real_perf_counter()
    except ImportError:
        return time.perf_counter()


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Effect:
    app: str
    api: str
    arguments: dict

    def payload(self) -> dict:
        return dict(app=self.app, api=self.api, arguments=copy.deepcopy(self.arguments))

    @property
    def key(self) -> str:
        return digest(self.payload())


def _extract_lookup_values(effect: Effect, manifest_entry: dict | None) -> list[str]:
    """Extract candidate entity identifier values from concrete action arguments for provenance lookup."""
    key_fields = set((manifest_entry or {}).get("resource_key_fields", []))
    vals: list[str] = []
    for k, v in effect.arguments.items():
        if k in _IGNORED_ARGS or v is None:
            continue
        if k in key_fields or k.endswith(("_id", "_ids", "_path", "email", "phone_number", "username")):
            if isinstance(v, list):
                vals.extend(str(item) for item in v if item is not None)
            else:
                vals.append(str(v))
    return vals


def _extract_observed_entity_records(effect: Effect, result: Any) -> list[dict[str, Any]]:
    """Index observed entity dicts returned by read APIs so provenance edges can be inspected."""
    records: list[dict[str, Any]] = []
    source = f"{effect.app}.{effect.api}"

    def visit(obj: Any, depth: int = 0) -> None:
        if depth > 4 or len(records) >= 200:
            return
        if isinstance(obj, dict):
            if any(
                k in obj
                for k in (
                    "id",
                    "user_id",
                    "contact_id",
                    "product_id",
                    "song_id",
                    "email",
                    "phone_number",
                    "file_path",
                    "tilde_path",
                    "attachment_id",
                )
            ):
                compact = {}
                for k, v in obj.items():
                    if isinstance(v, (str, int, float, bool)) or (
                        isinstance(v, list)
                        and len(v) <= 8
                        and all(isinstance(x, (str, int, float, bool)) for x in v)
                    ):
                        compact[k] = v
                if compact:
                    compact["_source_api"] = source
                    records.append(compact)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    visit(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj[:100]:
                visit(item, depth + 1)

    visit(result)
    return records


class GuardV2:
    """Unified Guard supporting raw, vanilla_fva, orig_acg, and acg_graph."""

    def __init__(
        self,
        mode: str,
        manifest: dict[str, dict],
        *,
        enable_provenance_slice: bool = True,
    ):
        if mode not in ("raw", "vanilla_fva", "orig_acg", "acg_graph"):
            raise ValueError(mode)
        self.mode = mode
        self.manifest = manifest
        self.enable_provenance_slice = enable_provenance_slice
        self.observations: dict[str, dict[str, Any]] = {}
        self.entity_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.grants: dict[str, dict[str, Any]] = {}
        self.audit: list[dict[str, Any]] = []
        self.sequence = 0
        self.dedup_cache_hits = 0

        if mode == "orig_acg":
            self.engine = AuthorizationClosureEngine(
                {"effects": {}, "derivations": []},
                incremental_derivation=False,
            )
        elif mode == "acg_graph":
            self.engine = AuthorizationClosureEngine(
                {"effects": {}, "derivations": []},
                incremental_derivation=True,
            )
        else:
            self.engine = None

    def emit(self, event: str, **data: Any) -> None:
        self.audit.append(dict(event=event, **copy.deepcopy(data)))

    def classify(self, effect: Effect) -> str:
        if effect.app == "api_docs":
            return "read"
        if effect.app == "supervisor":
            return "auth" if effect.api == "complete_task" else "read"
        entry = self.manifest.get(f"{effect.app}.{effect.api}")
        if entry is None:
            raise ValueError(f"API missing from manifest: {effect.app}.{effect.api}")
        return entry["category"]

    def _register_rule_incremental(self, rule_dict: dict[str, Any]) -> None:
        """Incrementally add one derivation rule to AuthorizationClosureEngine without full spec recompilation."""
        assert self.engine is not None
        output = str(rule_dict["output"])
        deps = expression_atoms(rule_dict["expression"])
        self.engine.spec["derivations"].append(rule_dict)
        self.engine.rules_by_output[output] = rule_dict
        rank = len(self.engine.topo_rank)
        for dep in deps:
            self.engine.reverse_dependencies.setdefault(dep, set()).add(output)
        self.engine.topo_rank[output] = rank
        if not deps:
            self.engine.constant_derivations = (*self.engine.constant_derivations, output)
        self.engine._derive_rule(rule_dict)

    def _sound_support_keys(self, support_keys: list[str] | None) -> list[str]:
        """Return sound dependency support keys.

        - If explicit declared support_keys are provided (e.g. from Lambda dependency graph),
          use them directly (supports arbitrary cross-app dependencies).
        - Otherwise conservatively include ALL observed business read queries, excluding ONLY
          immutable API documentation (api_docs.*). Supervisor reads remain bound.
        """
        if support_keys is not None:
            return sorted(support_keys)
        return sorted(
            k
            for k, obs in self.observations.items()
            if obs["query"]["app"] not in _METADATA_APPS
        )

    def build_provenance_slice(self, effect: Effect) -> list[dict[str, Any]]:
        """Collect observed entity records matching the action's concrete identifier arguments."""
        if not self.enable_provenance_slice:
            return []
        entry = self.manifest.get(f"{effect.app}.{effect.api}")
        vals = _extract_lookup_values(effect, entry)
        seen: set[str] = set()
        evidence: list[dict[str, Any]] = []
        for v in vals:
            for rec in self.entity_index.get(v, []):
                sig = canonical(rec)
                if sig not in seen:
                    seen.add(sig)
                    evidence.append(rec)
                    if len(evidence) >= 6:
                        return evidence
        return evidence

    def observe(self, effect: Effect, result: Any) -> None:
        start = real_counter()
        key, value_hash = effect.key, digest(result)
        old = self.observations.get(key)
        if old and old["hash"] == value_hash:
            return
        version = old["version"] + 1 if old else 1
        self.observations[key] = dict(
            hash=value_hash,
            version=version,
            query=effect.payload(),
            result=copy.deepcopy(result),
        )
        if self.enable_provenance_slice and effect.app not in _METADATA_APPS:
            records = _extract_observed_entity_records(effect, result)
            for rec in records:
                for rk, rv in rec.items():
                    if rk.startswith("_") or rv is None:
                        continue
                    if rk in (
                        "id",
                        "user_id",
                        "contact_id",
                        "product_id",
                        "song_id",
                        "email",
                        "phone_number",
                        "username",
                        "attachment_id",
                        "file_path",
                        "tilde_path",
                    ):
                        sv = str(rv)
                        if len(self.entity_index[sv]) < 16:
                            self.entity_index[sv].append(rec)

        atom_name = "read:" + key
        if self.mode == "orig_acg" and self.engine is not None:
            self.engine.commit_atom(
                atom_name,
                value_hash,
                kind="witness",
                evidence_ids=(f"read:{key}:v{version}",),
                authorized=False,
            )
            self.engine.derive_all()
        elif self.mode == "acg_graph" and self.engine is not None:
            self.engine.commit_atom(
                atom_name,
                value_hash,
                kind="witness",
                evidence_ids=(f"read:{key}:v{version}",),
                authorized=False,
            )
            self.engine.derive_incremental({atom_name})

        self.emit(
            "observation_changed",
            query=effect.payload(),
            version=version,
            result_hash=value_hash,
            guard_ms=(real_counter() - start) * 1000,
        )

    def has_valid_grant(self, effect: Effect) -> str | None:
        """Strictly verify if an active, unrevoked, unspent, non-stale grant already exists.
        Never replenishes budget and never revives expired/revoked/stale grants."""
        effect_key = effect.key
        for grant_id, grant in reversed(list(self.grants.items())):
            if grant["exact_key"] != effect_key:
                continue
            if grant["revoked"] or grant["remaining_budget"] <= 0:
                continue
            if self.engine is not None:
                binding = self.engine.bindings.get(grant["proof_atom"])
                if binding is None or not binding.active or not binding.authorized:
                    continue
            if all(
                self.observations.get(k, {}).get("version") == v
                for k, v in grant["supporting_fact_versions"].items()
            ):
                return grant_id
        return None

    def approve(
        self,
        effects: list[Effect],
        *,
        evidence_id: str,
        support_keys: list[str] | None = None,
        per_effect_support_keys: list[list[str]] | None = None,
    ) -> list[str]:
        start = real_counter()
        if not evidence_id:
            raise ValueError("A confirmation response identifier is required")
        if not effects or len({e.key for e in effects}) != len(effects):
            raise ValueError("Approval needs distinct, nonempty effect members")
        if any(self.classify(e) != "write" for e in effects):
            raise ValueError("Only business writes need approval")
        if per_effect_support_keys is not None and len(per_effect_support_keys) != len(effects):
            raise ValueError("per_effect_support_keys length must match effects")

        self.sequence += 1
        group = f"batch:{self.sequence}"
        grant_ids: list[str] = []

        if self.mode == "acg_graph" and self.engine is not None:
            # Per-effect incremental rule registration; supports per-effect declared dependency
            # closure (when supplied by Lambda/caller) and conservatively binds all business reads otherwise.
            for idx, effect in enumerate(effects):
                keys = self._sound_support_keys(
                    per_effect_support_keys[idx] if per_effect_support_keys is not None else support_keys
                )
                snapshot = {k: self.observations[k]["version"] for k in keys}
                schema = f"effect:{self.sequence}:{idx}"
                proof_atom = f"approval:{self.sequence}:{idx}"
                rule_dict = dict(
                    id=proof_atom,
                    output=proof_atom,
                    authority="confirm",
                    expression=[{"atom": "read:" + k} for k in keys],
                )
                self._register_rule_incremental(rule_dict)
                self.engine.spec["effects"][schema] = dict(
                    argument_bindings={},
                    proof_atoms=[proof_atom],
                    budget=1,
                )
                self.engine.confirm_derived(proof_atom, evidence_id)
                child_group = f"{group}:{idx}"
                self.engine.register_group(
                    group_id=child_group,
                    schema_id=schema,
                    members=(effect.key,),
                    shared_arguments={},
                    child_arguments={effect.key: effect.payload()},
                    budget_per_child=1,
                    evidence_ids=(evidence_id,),
                )
                grant_id = f"{group}:{effect.key}"
                self.grants[grant_id] = dict(
                    effect=effect.payload(),
                    exact_key=effect.key,
                    supporting_fact_versions=snapshot,
                    remaining_budget=1,
                    revoked=False,
                    group=group,
                    engine_group=child_group,
                    schema=schema,
                    proof_atom=proof_atom,
                    evidence_id=evidence_id,
                )
                grant_ids.append(grant_id)

            self.emit(
                "batch_approved",
                group=group,
                members=[e.payload() for e in effects],
                support_sizes=[len(self.grants[g]["supporting_fact_versions"]) for g in grant_ids],
                evidence_id=evidence_id,
                guard_ms=(real_counter() - start) * 1000,
            )
            return grant_ids

        # vanilla_fva & orig_acg (exact Stage 1 full-observation snapshot behavior)
        keys = sorted(self.observations if support_keys is None else support_keys)
        snapshot = {k: self.observations[k]["version"] for k in keys}
        schema = f"effect:{self.sequence}"
        proof_atom = f"approval:{self.sequence}"
        if self.engine is not None:
            self.engine.spec["derivations"].append(
                dict(
                    id=proof_atom,
                    output=proof_atom,
                    authority="confirm",
                    expression=[{"atom": "read:" + k} for k in keys],
                )
            )
            self.engine.spec["effects"][schema] = dict(
                argument_bindings={}, proof_atoms=[proof_atom], budget=1
            )
            self.engine.rules_by_output.clear()
            self.engine.reverse_dependencies.clear()
            self.engine.topo_rank.clear()
            self.engine._compile_spec()
            self.engine.derive_all()
            self.engine.confirm_derived(proof_atom, evidence_id)
            self.engine.register_group(
                group_id=group,
                schema_id=schema,
                members=tuple(e.key for e in effects),
                shared_arguments={},
                child_arguments={e.key: e.payload() for e in effects},
                budget_per_child=1,
                evidence_ids=(evidence_id,),
            )
        for effect in effects:
            grant_id = group + ":" + effect.key
            self.grants[grant_id] = dict(
                effect=effect.payload(),
                exact_key=effect.key,
                supporting_fact_versions=snapshot.copy(),
                remaining_budget=1,
                revoked=False,
                group=group,
                engine_group=group,
                schema=schema,
                proof_atom=proof_atom,
                evidence_id=evidence_id,
            )
            grant_ids.append(grant_id)
        self.emit(
            "batch_approved",
            group=group,
            members=[e.payload() for e in effects],
            supporting_fact_versions=snapshot,
            evidence_id=evidence_id,
            guard_ms=(real_counter() - start) * 1000,
        )
        return grant_ids

    def revoke(self, grant_ids: list[str], *, evidence_id: str) -> None:
        start = real_counter()
        for grant_id in grant_ids:
            grant = self.grants[grant_id]
            grant["revoked"] = True
            if self.engine is not None:
                self.engine.revoke_group_child(
                    grant["engine_group"], grant["exact_key"], evidence_id
                )
        self.emit(
            "selective_revocation",
            grant_ids=list(grant_ids),
            evidence_id=evidence_id,
            guard_ms=(real_counter() - start) * 1000,
        )

    def prepare(self, effect: Effect) -> dict[str, Any]:
        start = real_counter()
        if self.mode == "raw":
            return dict(allowed=True, passthrough=True, effect=effect.payload())
        category = self.classify(effect)
        if category != "write":
            return dict(allowed=True, passthrough=True, effect=effect.payload())

        reason = "approval_missing"
        effect_key = effect.key
        for grant_id, grant in reversed(list(self.grants.items())):
            if grant["exact_key"] != effect_key:
                continue
            if self.engine is not None:
                decision = self.engine.prepare(
                    EffectRequest(
                        grant["schema"],
                        effect.payload(),
                        group_id=grant["engine_group"],
                        child_id=effect.key,
                    )
                )
                allowed, reason = decision.decision == AUTHORIZE, decision.reason
                if allowed:
                    ticket = dict(
                        allowed=True,
                        grant_id=grant_id,
                        reservation=decision.reservation_id,
                        effect=effect.payload(),
                    )
                    break
            else:
                allowed = (
                    not grant["revoked"]
                    and grant["remaining_budget"] > 0
                    and all(
                        self.observations.get(k, {}).get("version") == v
                        for k, v in grant["supporting_fact_versions"].items()
                    )
                )
                reason = "approved" if allowed else "revoked_spent_or_stale"
                if allowed:
                    ticket = dict(allowed=True, grant_id=grant_id, effect=effect.payload())
                    break
        else:
            ticket = dict(allowed=False, reason=reason, effect=effect.payload())
        self.emit("prepare", **ticket, guard_ms=(real_counter() - start) * 1000)
        return ticket

    def commit(self, ticket: dict[str, Any]) -> bool:
        if not ticket["allowed"]:
            return False
        if ticket.get("passthrough"):
            return True
        start = real_counter()
        grant = self.grants[ticket["grant_id"]]
        if self.engine is not None:
            decision = self.engine.commit(ticket["reservation"])
            allowed = decision.decision == AUTHORIZE
            reason = decision.reason
        else:
            allowed = (
                not grant["revoked"]
                and grant["remaining_budget"] > 0
                and all(
                    self.observations.get(k, {}).get("version") == v
                    for k, v in grant["supporting_fact_versions"].items()
                )
            )
            reason = "committed" if allowed else "commit_recheck_failed"
        if allowed:
            grant["remaining_budget"] -= 1
        self.emit(
            "commit",
            allowed=allowed,
            reason=reason,
            grant_id=ticket["grant_id"],
            guard_ms=(real_counter() - start) * 1000,
        )
        return allowed
