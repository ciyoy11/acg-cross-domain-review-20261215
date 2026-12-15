"""Merge a preregistered method-version repair subset without reward selection."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"result root must be an object: {path}")
    return value


def valid_complete(row: dict[str, Any]) -> bool:
    reward = row.get("reward_info")
    return (
        row.get("termination_reason") not in {
            "infrastructure_error",
            "unexpected_error",
            "timeout",
        }
        and isinstance(reward, dict)
        and reward.get("reward") is not None
        and isinstance(row.get("messages"), list)
        and bool(row["messages"])
    )


def task_map(payload: dict[str, Any], source: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for simulation in payload.get("simulations") or []:
        task_id = str(simulation.get("task_id"))
        if task_id in rows:
            raise RuntimeError(f"duplicate task {task_id} in {source}")
        rows[task_id] = simulation
    return rows


def task_ids(value: str) -> list[str]:
    rows = [item.strip() for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("replacement task IDs must be unique")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-size", type=int, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--replacement-task-ids", type=task_ids, required=True)
    parser.add_argument("--base-version", required=True)
    parser.add_argument("--replacement-version", required=True)
    parser.add_argument("--equivalence-record", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    inventory = {str(index) for index in range(args.inventory_size)}
    replacement_ids = set(args.replacement_task_ids)
    if not replacement_ids.issubset(inventory):
        raise RuntimeError("replacement task IDs are outside the inventory")
    equivalence = read(args.equivalence_record)
    if not equivalence.get("passed"):
        raise RuntimeError("non-repair branch equivalence gate did not pass")
    base_payload = read(args.base)
    if equivalence.get("schema") == "acg-fixed-trajectory-version-equivalence-v1":
        if equivalence.get("source_results_sha256") != sha256(args.base):
            raise RuntimeError("equivalence record belongs to a different base result")
        if set(equivalence.get("replacement_task_ids", [])) != replacement_ids:
            raise RuntimeError("replacement task set differs from CPU divergence gate")
        if set(equivalence.get("unchanged_task_ids", [])) != inventory - replacement_ids:
            raise RuntimeError("CPU equivalence does not cover every reused task")
    replacement_payload = read(args.replacement)
    base = task_map(base_payload, args.base)
    replacement = task_map(replacement_payload, args.replacement)
    if set(base) != inventory:
        raise RuntimeError("base result is not a complete inventory")
    if set(replacement) != replacement_ids:
        raise RuntimeError("replacement result does not exactly match preregistered IDs")
    invalid_base = sorted(task for task, row in base.items() if not valid_complete(row))
    invalid_replacement = sorted(
        task for task, row in replacement.items() if not valid_complete(row)
    )
    if invalid_base or invalid_replacement:
        raise RuntimeError(
            f"incomplete trajectories: base={invalid_base}, replacement={invalid_replacement}"
        )
    for task in replacement_ids:
        for field in ("seed", "trial"):
            if base[task].get(field) != replacement[task].get(field):
                raise RuntimeError(f"replacement {field} differs from frozen task {task}")
    selected = {
        task: replacement[task] if task in replacement_ids else base[task]
        for task in inventory
    }
    output = dict(base_payload)
    output["simulations"] = [selected[str(index)] for index in range(args.inventory_size)]
    args.output_dir.mkdir(parents=True)
    result_path = args.output_dir / "results.json"
    result_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    unaffected = sorted(inventory - replacement_ids, key=int)
    unchanged_hashes = {
        task: {
            "base": canonical_sha256(base[task]),
            "merged": canonical_sha256(selected[task]),
        }
        for task in unaffected
    }
    if any(row["base"] != row["merged"] for row in unchanged_hashes.values()):
        raise RuntimeError("an unaffected trajectory changed during merge")
    manifest = {
        "schema": "tau-preregistered-versioned-repair-hit-merge-v1",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection_rule": (
            "replace exactly the preregistered repair-hit task IDs with their first "
            f"complete {args.replacement_version} trajectories; retain every other {args.base_version} trajectory; never "
            "inspect reward to choose a source"
        ),
        "base_version": args.base_version,
        "replacement_version": args.replacement_version,
        "inventory_size": args.inventory_size,
        "replacement_task_ids": sorted(replacement_ids, key=int),
        "unaffected_task_ids": unaffected,
        "sources": {
            "base": {"path": str(args.base), "sha256": sha256(args.base)},
            "replacement": {
                "path": str(args.replacement),
                "sha256": sha256(args.replacement),
            },
            "equivalence_record": {
                "path": str(args.equivalence_record),
                "sha256": sha256(args.equivalence_record),
            },
        },
        "unaffected_canonical_sha256": unchanged_hashes,
        "unaffected_trajectory_equivalence": True,
        "results_sha256": sha256(result_path),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "inventory": args.inventory_size,
                "replaced": len(replacement_ids),
                "unaffected": len(unaffected),
                "unaffected_equivalence": True,
                "results_sha256": manifest["results_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
