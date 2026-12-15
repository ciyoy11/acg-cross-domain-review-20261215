"""Run ordered infrastructure-only recoveries for arbitrary frozen Tau conditions."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
sys.path.insert(0, str(ROOT / "scripts"))

from runtime_common import health_gate, utc_now, write_json


def incomplete_task_ids(results_path: Path, expected: list[str]) -> list[str]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    by_task = {
        str(row.get("task_id")): row for row in payload.get("simulations") or []
    }
    incomplete = []
    for task_id in expected:
        row = by_task.get(task_id)
        reward = row.get("reward_info") if isinstance(row, dict) else None
        if (
            row is None
            or row.get("termination_reason")
            in {"infrastructure_error", "unexpected_error", "timeout"}
            or not isinstance(reward, dict)
            or reward.get("reward") is None
            or not isinstance(row.get("messages"), list)
            or not row["messages"]
        ):
            incomplete.append(task_id)
    return incomplete


def condition_tasks(value: str) -> tuple[str, list[str]]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("condition task set must be CONDITION=id,id")
    condition, raw_ids = value.split("=", 1)
    task_ids = [item.strip() for item in raw_ids.split(",") if item.strip()]
    if not condition or not task_ids or len(task_ids) != len(set(task_ids)):
        raise argparse.ArgumentTypeError("condition task set must be nonempty and unique")
    return condition, task_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("airline", "retail"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--condition-task-ids", action="append", type=condition_tasks, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = args.condition_task_ids
    conditions = [condition for condition, _ in rows]
    if len(conditions) != len(set(conditions)) or any(condition not in config["conditions"] for condition in conditions):
        raise RuntimeError("condition set is duplicated or not frozen in config")
    for role in ("agent_model", "user_model", "policy_model"):
        key_env = config[role]["key_env"]
        if not os.environ.get(key_env):
            raise RuntimeError(f"{key_env} is required in process memory")
    args.output_root.mkdir(parents=True)
    status_path = args.output_root / "status.json"
    status = {
        "schema": "tau-targeted-condition-recovery-chain-status-v1",
        "domain": args.domain,
        "status": "running",
        "started_at": utc_now(),
        "pid": os.getpid(),
        "completed_conditions": [],
        "frozen_task_ids": {condition: task_ids for condition, task_ids in rows},
    }
    write_json(status_path, status)
    runner = ROOT / "scripts" / f"run_tau_{args.domain}.py"
    try:
        for condition, task_ids in rows:
            status["current_condition"] = condition
            write_json(status_path, status)
            health_gate(config, args.output_root / f"health_{condition}.json")
            output_dir = args.output_root / condition
            log_path = args.output_root / f"{condition}.log"
            command = [
                str(PYTHON),
                str(runner),
                "--condition",
                condition,
                "--config",
                str(args.config),
                "--output-dir",
                str(output_dir),
                "--run-name",
                f"{args.run_prefix}_{condition}_seed300",
                "--task-ids",
                *task_ids,
            ]
            started = time.monotonic()
            with log_path.open("w", encoding="utf-8", newline="\n") as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"{args.domain}/{condition} recovery exited {completed.returncode}; inspect {log_path}")
            manifest_path = output_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            unresolved = incomplete_task_ids(Path(manifest["results_path"]), task_ids)
            if unresolved:
                raise RuntimeError(
                    f"{args.domain}/{condition} has incomplete infrastructure cases: {unresolved}"
                )
            status["completed_conditions"].append(
                {
                    "condition": condition,
                    "task_ids": task_ids,
                    "completed_at": utc_now(),
                    "wall_seconds": time.monotonic() - started,
                    "manifest": str(manifest_path),
                }
            )
            write_json(status_path, status)
        status["status"] = "completed"
        status["current_condition"] = None
        status["completed_at"] = utc_now()
        write_json(status_path, status)
        return 0
    except Exception as error:
        status["status"] = "failed"
        status["failed_at"] = utc_now()
        status["error_type"] = type(error).__name__
        status["error"] = str(error)
        write_json(status_path, status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
