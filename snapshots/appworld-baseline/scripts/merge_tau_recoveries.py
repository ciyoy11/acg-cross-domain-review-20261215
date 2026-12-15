"""Merge arbitrary Tau condition recoveries with the frozen first-valid rule."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_valid(simulation: dict) -> bool:
    reward = simulation.get("reward_info")
    return (
        simulation.get("termination_reason") not in {"infrastructure_error", "unexpected_error", "timeout"}
        and isinstance(reward, dict)
        and reward.get("reward") is not None
        and isinstance(simulation.get("messages"), list)
        and bool(simulation["messages"])
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-size", type=int, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-unresolved", action="store_true")
    args = parser.parse_args()
    if args.inventory_size <= 0:
        raise ValueError("inventory size must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    sources = [args.base, *args.recovery]
    payloads = [read(path) for path in sources]
    inventory = {str(index) for index in range(args.inventory_size)}
    attempts: dict[str, list[tuple[int, dict]]] = {task_id: [] for task_id in inventory}
    for source_index, payload in enumerate(payloads):
        seen: set[str] = set()
        for simulation in payload.get("simulations") or []:
            task_id = str(simulation.get("task_id"))
            if task_id not in attempts:
                raise RuntimeError(f"unexpected task id {task_id} in {sources[source_index]}")
            if task_id in seen:
                raise RuntimeError(f"duplicate task id {task_id} in one source")
            seen.add(task_id)
            attempts[task_id].append((source_index, simulation))
    selected: dict[str, dict] = {}
    selection = []
    unresolved = []
    for task_id in sorted(inventory, key=int):
        candidates = attempts[task_id]
        selected_position = next(
            (position for position, (_, row) in enumerate(candidates) if is_valid(row)),
            None,
        )
        if selected_position is None:
            unresolved.append(task_id)
            continue
        source_index, row = candidates[selected_position]
        selected[task_id] = row
        selection.append(
            {
                "task_id": task_id,
                "selected_source_index": source_index,
                "selected_source": str(sources[source_index]),
                "selected_reward": row["reward_info"]["reward"],
                "attempt_sources_seen": len(candidates),
                "earlier_invalid_sources": selected_position,
            }
        )
    if unresolved and not args.allow_unresolved:
        raise RuntimeError(f"unresolved tasks: {unresolved}")
    output = dict(payloads[0])
    output["simulations"] = [
        selected[str(index)] for index in range(args.inventory_size) if str(index) in selected
    ]
    args.output_dir.mkdir(parents=True)
    result_path = args.output_dir / "results.json"
    result_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "tau-first-valid-recovery-merge-v1",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection_rule": "first chronological complete non-infrastructure trajectory per task; never best reward",
        "task_count": len(selected),
        "inventory_count": args.inventory_size,
        "unresolved": unresolved,
        "complete_inventory": not unresolved,
        "sources": [
            {"index": index, "path": str(path), "sha256": sha256(path)}
            for index, path in enumerate(sources)
        ],
        "selection": selection,
        "results_sha256": sha256(result_path),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "tasks": len(selected),
                "unresolved": unresolved,
                "recovered": sum(row["selected_source_index"] > 0 for row in selection),
                "results_sha256": manifest["results_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
