"""Finalize complete Tau cross-model trajectories without rerunning them."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provider_models(value: Any) -> set[str]:
    models: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "model" and isinstance(child, str):
                models.add(child.split("/")[-1])
            else:
                models.update(provider_models(child))
    elif isinstance(value, list):
        for child in value:
            models.update(provider_models(child))
    return models


def validate_models(simulations: list[dict[str, Any]], expected_agent: str, expected_user: str) -> dict[str, Any]:
    checked: Counter = Counter()
    model_free = []
    invalid = []
    for simulation in simulations:
        for index, message in enumerate(simulation.get("messages") or []):
            role = str(message.get("role") or "")
            if role not in {"assistant", "user"} or message.get("raw_data") is None:
                continue
            models = sorted(provider_models(message["raw_data"]))
            if not models:
                model_free.append({"task_id": str(simulation["task_id"]), "index": index, "role": role})
                continue
            expected = expected_agent if role == "assistant" else expected_user
            checked[role] += 1
            if models != [expected]:
                invalid.append(
                    {
                        "task_id": str(simulation["task_id"]),
                        "index": index,
                        "role": role,
                        "models": models,
                        "expected": expected,
                    }
                )
    return {
        "valid": bool(checked["assistant"] and checked["user"]) and not invalid,
        "validation_rule": "all_present_provider_model_values_equal_expected; model-free mediator turns counted separately",
        "transport_exact_model_assertion": True,
        "checked_messages": sum(checked.values()),
        "checked_by_role": dict(checked),
        "model_free_mediator_messages": len(model_free),
        "model_free_mediator_rows": model_free,
        "invalid": invalid,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("airline", "retail"), required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.condition not in config["conditions"]:
        raise RuntimeError("condition is not frozen in config")
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    simulations = payload.get("simulations") or []
    expected_count = 50 if args.domain == "airline" else 114
    expected_ids = {str(index) for index in range(expected_count)}
    by_task = {str(row.get("task_id")): row for row in simulations}
    if len(simulations) != expected_count or set(by_task) != expected_ids:
        raise RuntimeError("result inventory is incomplete or duplicated")
    ordered = [by_task[str(index)] for index in range(expected_count)]
    incomplete = [
        str(row["task_id"])
        for row in ordered
        if row.get("termination_reason") == "infrastructure_error"
        or not isinstance(row.get("reward_info"), dict)
        or row["reward_info"].get("reward") is None
        or not isinstance(row.get("messages"), list)
        or not row["messages"]
    ]
    if incomplete:
        raise RuntimeError(f"targeted recovery is required: {incomplete}")
    validation = validate_models(
        ordered,
        config["agent_model"]["required_returned"],
        config["user_model"]["required_returned"],
    )
    if not validation["valid"]:
        raise RuntimeError("returned-model validation failed")
    rewards = [float(row["reward_info"]["reward"]) for row in ordered]
    manifest = {
        "schema": f"acg-{args.domain}-condition-result",
        "status": "complete_from_existing_trajectories",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "condition": args.condition,
        "task_ids": [str(index) for index in range(expected_count)],
        "config_sha256": sha256(args.config),
        "results_path": str(args.results.resolve()),
        "results_sha256": sha256(args.results),
        "rewards": rewards,
        "mean_reward": sum(rewards) / expected_count,
        "termination_reasons": [str(row["termination_reason"]) for row in ordered],
        "returned_model_validation": validation,
        "trajectory_reruns_for_finalization": 0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "condition": args.condition,
                "tasks": expected_count,
                "mean_reward": manifest["mean_reward"],
                "checked_by_role": validation["checked_by_role"],
                "model_free_mediator_messages": validation["model_free_mediator_messages"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
