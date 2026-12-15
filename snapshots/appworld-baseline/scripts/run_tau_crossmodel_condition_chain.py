"""Run a frozen ordered Tau condition chain with per-condition health gates."""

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


def conditions(value: str) -> list[str]:
    rows = [item.strip() for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("conditions must be a nonempty unique comma list")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("airline", "retail"), required=True)
    parser.add_argument("--conditions", type=conditions, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--provider-tag", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if any(condition not in config["conditions"] for condition in args.conditions):
        raise RuntimeError("requested condition is not frozen in config")
    for role in ("agent_model", "user_model", "policy_model"):
        key_env = config[role]["key_env"]
        if not os.environ.get(key_env):
            raise RuntimeError(f"{key_env} is required in process memory")
    provider_root = args.output_root / args.provider_tag
    if provider_root.exists():
        raise FileExistsError(provider_root)
    provider_root.mkdir(parents=True)
    status_path = provider_root / "status.json"
    status = {
        "schema": "tau-crossmodel-condition-chain-status-v1",
        "domain": args.domain,
        "provider_tag": args.provider_tag,
        "conditions": args.conditions,
        "status": "running",
        "started_at": utc_now(),
        "current_condition": None,
        "completed_conditions": [],
        "pid": os.getpid(),
    }
    write_json(status_path, status)
    runner = ROOT / "scripts" / f"run_tau_{args.domain}.py"
    try:
        for condition in args.conditions:
            status["current_condition"] = condition
            status["condition_started_at"] = utc_now()
            write_json(status_path, status)
            health_gate(config, provider_root / f"health_{condition}.json")
            output_dir = provider_root / condition
            log_path = provider_root / f"{condition}.log"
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
            ]
            started = time.monotonic()
            with log_path.open("w", encoding="utf-8", newline="\n") as log:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{args.domain}/{condition} exited {completed.returncode}; inspect {log_path}"
                )
            status["completed_conditions"].append(
                {
                    "condition": condition,
                    "completed_at": utc_now(),
                    "wall_seconds": time.monotonic() - started,
                    "manifest": str(output_dir / "manifest.json"),
                    "log": str(log_path),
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
