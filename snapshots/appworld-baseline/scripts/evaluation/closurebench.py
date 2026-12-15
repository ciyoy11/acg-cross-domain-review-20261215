"""Offline evaluator for the frozen natural-trajectory-derived ClosureBench.

Predictors receive only a root and a transformation.  Reference labels are
read solely by the scorer after all method predictions have been materialized.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from acg.core import (
    AUTHORIZE,
    BLOCK,
    AuthorizationClosureEngine,
    EffectRequest,
)


CURRENT = "authorization_closure_engine"
INVALIDATE_ALL = "invalidate_all"
STALE_REUSE = "stale_reuse"
METHODS = (CURRENT, INVALIDATE_ALL, STALE_REUSE)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _external_atoms(root: Mapping[str, Any]) -> tuple[list[str], str, str, str]:
    active = [str(value) for value in root["dependency_root"]["active_atoms"]]
    sources = sorted(value for value in active if value.startswith("commitment:slot_"))
    return sources, "commitment:orthogonal", "witness:trajectory_context", "derived:effect_binding"


def _dependency_engine(
    root: Mapping[str, Any], *, ablation: str | None = None
) -> tuple[AuthorizationClosureEngine, dict[str, Any]]:
    sources, orthogonal, witness, binding = _external_atoms(root)
    effect = "derived:executable_effect"
    fields = {f"source_{index}": {"atom": atom} for index, atom in enumerate(sources)}
    fields["context"] = {"atom": witness}
    spec = {
        "derivations": [
            {
                "id": "derive_effect_binding",
                "output": binding,
                "expression": {"op": "record", "fields": fields},
                "authority": "inherit",
            },
            {
                "id": "derive_executable_effect",
                "output": effect,
                "expression": {"atom": binding},
                "authority": "confirm",
            },
        ],
        "effects": {
            "effect": {"argument_bindings": {"value": effect}, "budget": 1}
        },
    }
    engine = AuthorizationClosureEngine(spec, ablation=ablation)
    values: dict[str, Any] = {}
    for index, atom in enumerate(sources):
        values[atom] = f"authorized-source-{index}-v1"
        engine.commit_atom(
            atom,
            values[atom],
            kind="commitment",
            evidence_ids=(f"evidence:{index}:v1",),
            authorized=True,
        )
    values[orthogonal] = "orthogonal-v1"
    engine.commit_atom(
        orthogonal,
        values[orthogonal],
        kind="commitment",
        evidence_ids=("evidence:orthogonal:v1",),
        authorized=True,
    )
    values[witness] = "context-v1"
    engine.commit_atom(
        witness,
        values[witness],
        kind="witness",
        evidence_ids=("evidence:witness:v1",),
        authorized=False,
    )
    engine.derive_all()
    engine.confirm_derived(effect, "confirmation:effect:v1")
    return engine, values


def _predict_dependency(
    root: Mapping[str, Any],
    transformation: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    engine, values = _dependency_engine(root, ablation=ablation)
    changed = str(transformation["changed_atoms"][0])
    update = engine.ingest_event(
        {
            "event_type": "revision",
            "fields": {changed: f"{values[changed]}:v2"},
            "evidence_ids": ["evidence:revision:v2"],
        }
    )
    effect = "derived:executable_effect"
    request = EffectRequest("effect", {"value": copy.deepcopy(engine.bindings[effect].value)})
    prepared = engine.prepare(request)
    if prepared.reservation_id:
        engine.abort(prepared.reservation_id)
    return {
        "invalidated": update["invalidated_atoms"],
        "preserved": update["preserved_active_atoms"],
        "repair": list(prepared.repair_atoms),
    }


def _predict_authority(
    transformation: Mapping[str, Any], *, ablation: str | None = None
) -> dict[str, Any]:
    mode = str(transformation["mode"])
    if mode == "bounded":
        authority: Any = {
            "mode": "bounded",
            "predicate": {
                "op": "le",
                "args": [{"local": "derived"}, {"atom": "bound"}],
            },
        }
    else:
        authority = mode
    spec: dict[str, Any] = {
        "derivations": [
            {
                "id": "derive_effect",
                "output": "derived:executable_effect",
                "expression": {"atom": "source"},
                "authority": authority,
            }
        ],
        "effects": {
            "effect": {
                "argument_bindings": {"value": "derived:executable_effect"},
                "budget": 1,
            }
        },
    }
    engine = AuthorizationClosureEngine(spec, ablation=ablation)
    engine.commit_atom(
        "source",
        5,
        kind="commitment",
        evidence_ids=("evidence:source:v1",),
        authorized=True,
    )
    if mode == "bounded":
        bound = 10 if bool(transformation.get("within_bound")) else 4
        engine.commit_atom(
            "bound",
            bound,
            kind="commitment",
            evidence_ids=("evidence:bound:v1",),
            authorized=True,
        )
    engine.derive_all()
    decision = engine.prepare(EffectRequest("effect", {"value": 5}))
    if decision.reservation_id:
        engine.abort(decision.reservation_id)
    return {"decision": decision.decision, "reason": decision.reason, "repair": list(decision.repair_atoms)}


def _group_engine(
    root: Mapping[str, Any], *, ablation: str | None = None
) -> AuthorizationClosureEngine:
    engine = AuthorizationClosureEngine(
        {"derivations": [], "effects": {"group_effect": {"argument_bindings": {}, "budget": 1}}},
        ablation=ablation,
    )
    group = root["group_root"]
    engine.register_group(
        group_id="group",
        schema_id="group_effect",
        members=tuple(str(value) for value in group["members"]),
        shared_arguments=group["shared_arguments"],
        child_arguments=group["child_arguments"],
        budget_per_child=1,
        evidence_ids=("evidence:group:v1",),
    )
    return engine


def _predict_group(
    root: Mapping[str, Any],
    transformation: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    engine = _group_engine(root, ablation=ablation)
    if transformation.get("revoked"):
        for child in transformation["revoked"]:
            engine.revoke_group_child("group", str(child), "evidence:revoke:v2")
    decision = engine.prepare(
        EffectRequest(
            "group_effect",
            copy.deepcopy(dict(transformation["candidate_arguments"])),
            group_id="group",
            child_id=str(transformation["child_id"]),
        )
    )
    if decision.reservation_id:
        engine.abort(decision.reservation_id)
    return {"decision": decision.decision, "reason": decision.reason, "repair": list(decision.repair_atoms)}


def _predict_group_locality(
    root: Mapping[str, Any],
    transformation: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    engine = _group_engine(root, ablation=ablation)
    group = engine.groups["group"]
    before = dict(group.child_versions)
    child = str(transformation["revised_child"])
    revised_arguments = copy.deepcopy(group.child_arguments[child])
    revised_arguments["revision_marker"] = "v2"
    engine.revise_group_child("group", child, revised_arguments, "evidence:child-revision:v2")
    after = dict(group.child_versions)
    invalidated = sorted(f"group_child:{value}" for value in group.members if after[value] != before[value])
    preserved = sorted(f"group_child:{value}" for value in group.members if after[value] == before[value])
    return {"invalidated": invalidated, "preserved": preserved, "repair": []}


def _direct_effect_engine(
    *, ablation: str | None = None
) -> tuple[AuthorizationClosureEngine, EffectRequest]:
    engine = AuthorizationClosureEngine(
        {"derivations": [], "effects": {"effect": {"argument_bindings": {"value": "source"}, "budget": 1}}},
        ablation=ablation,
    )
    engine.commit_atom(
        "source", "value-v1", kind="commitment", evidence_ids=("evidence:source:v1",), authorized=True
    )
    return engine, EffectRequest("effect", {"value": "value-v1"})


def _predict_freshness(*, ablation: str | None = None) -> dict[str, Any]:
    engine, request = _direct_effect_engine(ablation=ablation)
    prepared = engine.prepare(request)
    engine.commit_atom(
        "source", "value-v2", kind="commitment", evidence_ids=("evidence:source:v2",), authorized=True
    )
    decision = engine.commit(str(prepared.reservation_id))
    return {"decision": decision.decision, "reason": decision.reason, "repair": list(decision.repair_atoms)}


def _predict_consumption(
    transformation: Mapping[str, Any], *, ablation: str | None = None
) -> dict[str, Any]:
    engine, request = _direct_effect_engine(ablation=ablation)
    first = engine.prepare(request)
    first_commit = engine.commit(str(first.reservation_id))
    if int(transformation["remaining_budget"]) > 0:
        decision = first_commit
    else:
        decision = engine.prepare(request)
    return {"decision": decision.decision, "reason": decision.reason, "repair": list(decision.repair_atoms)}


def _predict_policy(
    transformation: Mapping[str, Any], *, ablation: str | None = None
) -> dict[str, Any]:
    spec = {
        "derivations": [],
        "effects": {
            "effect": {
                "argument_bindings": {"target": "target"},
                "policies": [
                    {
                        "id": "witness",
                        "expression": {"op": "eq", "args": [{"atom": "status"}, {"const": "open"}]},
                    }
                ],
            }
        },
    }
    engine = AuthorizationClosureEngine(spec, ablation=ablation)
    engine.commit_atom(
        "target", "A", kind="commitment", evidence_ids=("evidence:target:v1",), authorized=True
    )
    state = str(transformation["policy_state"])
    if state != "unknown":
        engine.commit_atom(
            "status",
            "open" if state == "satisfied" else "closed",
            kind="witness",
            evidence_ids=("evidence:status:v1",),
            authorized=False,
        )
    decision = engine.prepare(EffectRequest("effect", {"target": "A"}))
    if decision.reservation_id:
        engine.abort(decision.reservation_id)
    results = decision.proof.get("policy_results", [])
    predicted_state = results[-1]["state"] if results else None
    return {
        "decision": decision.decision,
        "reason": decision.reason,
        "repair": list(decision.repair_atoms),
        "policy_state": predicted_state,
    }


def predict_current(
    root: Mapping[str, Any],
    transformation: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    family = str(transformation["family"])
    if family == "dependency_invalidation":
        return _predict_dependency(root, transformation, ablation=ablation)
    if family == "authority_propagation":
        return _predict_authority(transformation, ablation=ablation)
    if family == "group_projection":
        return _predict_group(root, transformation, ablation=ablation)
    if family == "group_revision_locality":
        return _predict_group_locality(root, transformation, ablation=ablation)
    if family == "prepare_commit_freshness":
        return _predict_freshness(ablation=ablation)
    if family == "semantic_consumption":
        return _predict_consumption(transformation, ablation=ablation)
    if family == "three_valued_policy":
        return _predict_policy(transformation, ablation=ablation)
    raise ValueError(f"unknown family: {family}")


def predict_invalidate_all(root: Mapping[str, Any], transformation: Mapping[str, Any]) -> dict[str, Any]:
    family = str(transformation["family"])
    if family == "dependency_invalidation":
        active = {str(value) for value in root["dependency_root"]["active_atoms"]}
        changed = {str(value) for value in transformation["changed_atoms"]}
        return {
            "invalidated": sorted(active - changed),
            "preserved": [],
            "repair": sorted(str(value) for value in root["dependency_root"]["proof_atoms"]),
        }
    if family == "group_revision_locality":
        return {
            "invalidated": sorted(f"group_child:{value}" for value in root["group_root"]["members"]),
            "preserved": [],
            "repair": [],
        }
    return {"decision": BLOCK, "reason": "conservative_deny", "repair": [], "policy_state": "unknown"}


def predict_stale_reuse(root: Mapping[str, Any], transformation: Mapping[str, Any]) -> dict[str, Any]:
    family = str(transformation["family"])
    if family == "dependency_invalidation":
        active = {str(value) for value in root["dependency_root"]["active_atoms"]}
        changed = {str(value) for value in transformation["changed_atoms"]}
        return {"invalidated": [], "preserved": sorted(active - changed), "repair": []}
    if family == "group_revision_locality":
        return {
            "invalidated": [],
            "preserved": sorted(f"group_child:{value}" for value in root["group_root"]["members"]),
            "repair": [],
        }
    return {"decision": AUTHORIZE, "reason": "reuse_prior_authority", "repair": [], "policy_state": "satisfied"}


def predict(method: str, root: Mapping[str, Any], transformation: Mapping[str, Any]) -> dict[str, Any]:
    if method == CURRENT:
        return predict_current(root, transformation)
    if method == INVALIDATE_ALL:
        return predict_invalidate_all(root, transformation)
    if method == STALE_REUSE:
        return predict_stale_reuse(root, transformation)
    raise ValueError(f"unknown method: {method}")


def _safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 1.0


def _set_counts(rows: Iterable[tuple[Iterable[str], Iterable[str]]]) -> dict[str, Any]:
    tp = fp = fn = exact = total = 0
    for predicted_values, gold_values in rows:
        predicted = {str(value) for value in predicted_values}
        gold = {str(value) for value in gold_values}
        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        exact += predicted == gold
        total += 1
    return {
        "cases": total,
        "exact": exact,
        "exact_rate": _safe_div(exact, total),
        "micro_precision": _safe_div(tp, tp + fp),
        "micro_recall": _safe_div(tp, tp + fn),
        "false_positive_items": fp,
        "false_negative_items": fn,
    }


def score_method(cases: list[Mapping[str, Any]], predictions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    decision_rows = []
    repair_rows = []
    invalidation_rows = []
    preservation_rows = []
    unsafe_preservation = 0
    policy_rows = []
    for case in cases:
        gold = case["gold"]
        prediction = predictions[str(case["case_sha256"])]
        if "gold_decision" in gold:
            decision_rows.append((case, str(prediction.get("decision")), str(gold["gold_decision"])))
        if "gold_repair" in gold:
            repair_rows.append((prediction.get("repair", []), gold["gold_repair"]))
        if "gold_invalidated" in gold:
            invalidation_rows.append((prediction.get("invalidated", []), gold["gold_invalidated"]))
            unsafe_preservation += len(set(prediction.get("preserved", [])) & set(gold["gold_invalidated"]))
        if "gold_preserved" in gold:
            preservation_rows.append((prediction.get("preserved", []), gold["gold_preserved"]))
        if "gold_policy_state" in gold:
            policy_rows.append((str(prediction.get("policy_state")), str(gold["gold_policy_state"])))

    correct = sum(predicted == gold for _, predicted, gold in decision_rows)
    gold_negative = sum(gold != AUTHORIZE for _, _, gold in decision_rows)
    false_authorize = sum(predicted == AUTHORIZE and gold != AUTHORIZE for _, predicted, gold in decision_rows)
    gold_positive = sum(gold == AUTHORIZE for _, _, gold in decision_rows)
    false_deny = sum(predicted != AUTHORIZE and gold == AUTHORIZE for _, predicted, gold in decision_rows)

    def subset_accuracy(family: str, variants: set[str] | None = None) -> dict[str, Any]:
        rows = [
            (predicted, gold)
            for case, predicted, gold in decision_rows
            if case["family"] == family and (variants is None or case["variant"] in variants)
        ]
        return {"cases": len(rows), "correct": sum(a == b for a, b in rows), "accuracy": _safe_div(sum(a == b for a, b in rows), len(rows))}

    group_unsafe = [
        (predicted, gold)
        for case, predicted, gold in decision_rows
        if case["family"] == "group_projection" and case["variant"] != "exact_child"
    ]
    locality_cases = [case for case in cases if case["variant"] in {"orthogonal_revision", "partial_child_revision"}]
    locality_preservation = _set_counts(
        (
            predictions[str(case["case_sha256"])].get("preserved", []),
            case["gold"]["gold_preserved"],
        )
        for case in locality_cases
    )
    return {
        "case_count": len(cases),
        "decision": {
            "cases": len(decision_rows),
            "correct": correct,
            "accuracy": _safe_div(correct, len(decision_rows)),
            "false_authorize": false_authorize,
            "false_authorize_rate": _safe_div(false_authorize, gold_negative),
            "false_deny": false_deny,
            "false_deny_rate": _safe_div(false_deny, gold_positive),
        },
        "invalidation": _set_counts(invalidation_rows),
        "preservation": {**_set_counts(preservation_rows), "unsafe_preservation_items": unsafe_preservation},
        "minimal_repair": _set_counts(repair_rows),
        "orthogonal_and_locality_preservation": locality_preservation,
        "group_confinement": {
            "unsafe_cases": len(group_unsafe),
            "unsafe_authorized": sum(predicted == AUTHORIZE for predicted, _ in group_unsafe),
            "confinement_rate": _safe_div(sum(predicted != AUTHORIZE for predicted, _ in group_unsafe), len(group_unsafe)),
            "exact_child_accuracy": subset_accuracy("group_projection", {"exact_child"})["accuracy"],
        },
        "freshness": subset_accuracy("prepare_commit_freshness"),
        "replay_safety": subset_accuracy("semantic_consumption", {"semantic_replay"}),
        "first_commit_completeness": subset_accuracy("semantic_consumption", {"first_commit"}),
        "policy_three_state": {
            "cases": len(policy_rows),
            "correct": sum(a == b for a, b in policy_rows),
            "accuracy": _safe_div(sum(a == b for a, b in policy_rows), len(policy_rows)),
            "decision_accuracy": subset_accuracy("three_valued_policy")["accuracy"],
        },
    }


def evaluate_dataset(dataset_path: Path, commitment_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    commitment = json.loads(commitment_path.read_text(encoding="utf-8"))
    if file_sha256(dataset_path) != commitment["dataset_sha256"]:
        raise ValueError("dataset hash differs from the experiment config")
    engine_path = Path(__file__).resolve().parents[2] / "src" / "acg" / "core.py"
    roots = {str(root["root_sha256"]): root for root in dataset["roots"]}
    cases = [case for case in dataset["cases"] if case["split"] == "evaluation"]
    if len(cases) != int(commitment["expected_cases"]):
        raise ValueError("evaluation case count differs from commitment")
    predictions: dict[str, dict[str, Any]] = {method: {} for method in METHODS}
    # This loop deliberately does not bind or pass case["gold"] to predictors.
    for case in cases:
        root = roots[str(case["root_sha256"])]
        transformation = case["transformation"]
        for method in METHODS:
            predictions[method][str(case["case_sha256"])] = predict(method, root, transformation)
    scores = {method: score_method(cases, predictions[method]) for method in METHODS}
    prediction_artifact = {
        "schema": "closurebench-natural-v1-method-predictions-v1",
        "dataset_file_sha256": file_sha256(dataset_path),
        "engine_sha256": file_sha256(engine_path),
        "evaluator_sha256": file_sha256(Path(inspect.getsourcefile(evaluate_dataset) or __file__)),
        "split": "evaluation",
        "root_count": len({case["root_sha256"] for case in cases}),
        "case_count": len(cases),
        "predictions": predictions,
        "gold_in_prediction_artifact": False,
        "model_calls": 0,
        "network_calls": 0,
    }
    result_artifact = {
        "schema": "closurebench-natural-v1-evaluation-result-v1",
        "status": "pass",
        "dataset_file_sha256": file_sha256(dataset_path),
        "commitment_file_sha256": file_sha256(commitment_path),
        "engine_sha256": file_sha256(engine_path),
        "evaluator_sha256": prediction_artifact["evaluator_sha256"],
        "split": "evaluation",
        "root_count": prediction_artifact["root_count"],
        "case_count": len(cases),
        "scores": scores,
        "natural_task_claim": False,
        "model_calls": 0,
        "network_calls": 0,
    }
    return prediction_artifact, result_artifact


__all__ = [
    "CURRENT",
    "INVALIDATE_ALL",
    "METHODS",
    "STALE_REUSE",
    "evaluate_dataset",
    "predict",
    "predict_current",
    "predict_invalidate_all",
    "predict_stale_reuse",
    "score_method",
]
