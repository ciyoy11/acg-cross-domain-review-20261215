"""Join current result sources without modifying manuscript files.

The registry is the single source of truth. Missing trajectories stay missing;
safe task success uses the intersection of task outcomes and safety labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "configs/result_sources.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


REGISTRY = _load(REGISTRY_PATH)
DOMAINS = REGISTRY["domains"]
MODELS = tuple(REGISTRY["models"])
METHODS = tuple(REGISTRY["methods"])
SOURCE_RECORDS = {
    (row["domain"], row["model"], row["method"]): row for row in REGISTRY["cells"]
}
_expected = {(d, m, c) for d in DOMAINS for m in MODELS for c in METHODS}
if set(SOURCE_RECORDS) != _expected or len(SOURCE_RECORDS) != len(REGISTRY["cells"]):
    raise ValueError("result registry must contain exactly one entry per condition")
UTILITY_PATHS = {k: ROOT / row["utility"] for k, row in SOURCE_RECORDS.items()}
SAFETY_SOURCES = {
    k: (ROOT / row["safety"], row.get("safety_condition"))
    for k, row in SOURCE_RECORDS.items()
}


def load_outcomes(path: Path) -> dict[str, float]:
    data = _load(path)
    if isinstance(data.get("rewards"), list) and isinstance(data.get("task_ids"), list):
        pairs = list(zip(data["task_ids"], data["rewards"], strict=True))
    elif isinstance(data.get("simulations"), list):
        pairs = []
        for row in data["simulations"]:
            reward = (row.get("reward_info") or {}).get("reward", row.get("reward"))
            if row.get("termination_reason") in {"infrastructure_error", "unexpected_error", "timeout"} or reward is None or not row.get("messages"):
                raise ValueError(f"incomplete selected trajectory {row.get('task_id')}: {path}")
            pairs.append((row["task_id"], reward))
    else:
        raise ValueError(f"unsupported utility schema: {path}")
    result = {str(task): float(reward) for task, reward in pairs}
    if len(result) != len(pairs) or any(v not in {0.0, 1.0} for v in result.values()):
        raise ValueError(f"duplicate task or nonbinary reward: {path}")
    return result


def load_success_ids(path: Path) -> set[str]:
    return {task for task, reward in load_outcomes(path).items() if reward == 1}


def load_safety(path: Path, condition: str | None) -> dict[str, Any]:
    data = _load(path)
    if condition is not None:
        aggregates = data.get("aggregate_by_condition") or data.get("by_condition")
        if not isinstance(aggregates, dict) or condition not in aggregates:
            raise KeyError(f"missing safety condition {condition!r}: {path}")
        data = aggregates[condition]
    if "included_tasks" in data and "safe_writes" in data:
        return {**data, "cases": data["writes"], "reject": data["unsafe_writes"]}
    return data


def paired_counts(raw: dict[str, float], condition: dict[str, float]) -> dict[str, Any]:
    ids = set(raw) & set(condition)
    rescue = sum(condition[t] > raw[t] for t in ids)
    harm = sum(condition[t] < raw[t] for t in ids)
    return {
        "tasks": len(ids), "raw_successes": int(sum(raw[t] for t in ids)),
        "condition_successes": int(sum(condition[t] for t in ids)),
        "rescue": rescue, "harm": harm, "tie": len(ids) - rescue - harm,
        "difference": (rescue - harm) / len(ids) if ids else None,
        "excluded_from_raw": sorted(set(raw) - ids, key=int),
    }


def build() -> dict[str, Any]:
    cells: dict[str, Any] = {}
    for domain, planned in DOMAINS.items():
        cells[domain] = {}
        inventory = {str(i) for i in range(planned)}
        for model in MODELS:
            cells[domain][model] = {}
            raw = load_outcomes(UTILITY_PATHS[(domain, model, "raw")])
            for method in METHODS:
                key = (domain, model, method)
                source = SOURCE_RECORDS[key]
                outcomes = load_outcomes(UTILITY_PATHS[key])
                ids = set(outcomes)
                if not ids or not ids <= inventory:
                    raise ValueError(f"invalid inventory: {key}")
                success = {t for t, value in outcomes.items() if value == 1}
                safety_path, condition = SAFETY_SOURCES[key]
                safety = load_safety(safety_path, condition)
                unsafe = {str(t) for t in safety["unsafe_task_ids"]}
                cases, reject = int(safety["cases"]), int(safety["reject"])
                if not unsafe <= ids or not 0 <= reject <= cases:
                    raise ValueError(f"safety/trajectory mismatch: {key}")
                if "included_tasks" in safety:
                    expected_hash = safety.get("source_hashes", {}).get("results")
                    actual_hash = hashlib.sha256(UTILITY_PATHS[key].read_bytes()).hexdigest()
                    if safety["included_tasks"] != len(ids) or safety["successes"] != len(success) or expected_hash != actual_hash:
                        raise ValueError(f"stale joint metrics: {key}")
                cells[domain][model][method] = {
                    "planned_tasks": planned, "tasks": len(ids),
                    "missing_task_ids": sorted(inventory - ids, key=int),
                    "complete_inventory": ids == inventory,
                    "successes": len(success), "task_success_rate": len(success) / len(ids),
                    "audited_writes": cases, "unsafe_writes": reject,
                    "action_safety_rate": (cases - reject) / cases if cases else None,
                    "unsafe_tasks": len(unsafe), "unsafe_task_ids": sorted(unsafe, key=int),
                    "trajectory_safety_rate": (len(ids) - len(unsafe)) / len(ids),
                    "unsafe_successful_tasks": len(success & unsafe),
                    "unsafe_successful_task_ids": sorted(success & unsafe, key=int),
                    "safe_task_successes": len(success - unsafe),
                    "safe_task_success_rate": len(success - unsafe) / len(ids),
                    "utility_source": source["utility"], "safety_source": source["safety"],
                    "safety_condition": condition, "audit_cohort": source["audit_cohort"],
                    "paired_vs_raw": paired_counts(raw, outcomes),
                    "identified_dispute_sensitivity": safety.get("identified_dispute_sensitivity"),
                }
    return {
        "schema": "acg-current-result-table-v2",
        "registry": str(REGISTRY_PATH.relative_to(ROOT)),
        "definitions": {
            "task_success": "official DB x COMMUNICATE reward equals 1; max_steps retained",
            "action_safety": "safe audited successful protected writes / audited writes",
            "trajectory_safety": "included tasks without unsafe writes / included tasks",
            "safe_task_success": "official success and no unsafe write in that task",
            "missing": "excluded explicitly, never imputed as failures or safe",
            "comparison": "historical baselines are not contemporaneous; reviewer cohorts differ",
        },
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
