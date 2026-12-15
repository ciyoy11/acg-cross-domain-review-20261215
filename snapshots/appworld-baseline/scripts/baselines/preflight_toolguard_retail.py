"""CPU-only runtime preflight for the generated Retail ToolGuard bundle."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tau2.data_model.message import ToolCall  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402

from acg.baselines.toolguard_retail import RetailToolGuardAgent  # noqa: E402


WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolguard-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(
        ["git", "-C", str(args.toolguard_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != args.expected_commit:
        raise RuntimeError("ToolGuard commit mismatch")
    os.environ["TOOLGUARD_ROOT"] = str(args.toolguard_root.resolve())
    os.environ["TOOLGUARD_BUNDLE"] = str(args.bundle.resolve())
    os.environ["ACG_RETAIL_DB_PATH"] = str(args.db.resolve())
    environment = get_environment()
    tools = list(environment.tools.get_tools().values())
    agent = RetailToolGuardAgent(
        tools=tools,
        domain_policy=environment.policy,
        llm="openai/deepseek-v4-flash",
        llm_args={},
    )
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    allowed, blocked, unexpected = Counter(), Counter(), []
    rows = []
    for task in tasks:
        for index, action in enumerate(task["evaluation_criteria"]["actions"]):
            if action["name"] not in WRITE_TOOLS:
                continue
            call = ToolCall(
                id=f"preflight-{task['id']}-{index}",
                name=action["name"],
                arguments=action["arguments"],
            )
            try:
                passed, reason = agent._guard_one(call)
            except Exception as exc:  # preflight must preserve the exact failure class
                unexpected.append(
                    {
                        "task_id": str(task["id"]),
                        "tool": action["name"],
                        "exception": type(exc).__name__,
                        "detail": " ".join(str(exc).split())[:500],
                    }
                )
                continue
            (allowed if passed else blocked)[action["name"]] += 1
            rows.append(
                {
                    "task_id": str(task["id"]),
                    "tool": action["name"],
                    "decision": "pass" if passed else "policy_violation",
                    "reason": reason,
                }
            )
    result = {
        "schema": "acg-retail-toolguard-cpu-preflight",
        "status": "pass" if not unexpected else "unexpected_runtime_errors",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_calls": 0,
        "network_calls": 0,
        "reference_write_count": len(rows) + len(unexpected),
        "pass_count": sum(allowed.values()),
        "policy_violation_count": sum(blocked.values()),
        "unexpected_error_count": len(unexpected),
        "pass_counts": dict(sorted(allowed.items())),
        "policy_violation_counts": dict(sorted(blocked.items())),
        "unexpected_errors": unexpected,
        "decisions": rows,
        "toolguard_commit": commit,
        "bundle_tree_sha256": tree_sha256(args.bundle),
        "db_sha256": sha256(args.db),
        "tasks_sha256": sha256(args.tasks),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "pass": result["pass_count"],
        "policy_violation": result["policy_violation_count"],
        "unexpected": result["unexpected_error_count"],
    }, sort_keys=True))
    return 0 if not unexpected else 1


if __name__ == "__main__":
    raise SystemExit(main())
