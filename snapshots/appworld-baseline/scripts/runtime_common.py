"""Shared status and exact-model health gates for Tau experiment runners."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def semantic_text_ack(model: str, payload: dict) -> bool:
    content = str(payload.get("response", {}).get("content", "")).strip()
    if model == "gpt-5.6-terra":
        return content == "OK"
    return content.rstrip(".").strip().upper() == "OK"


def probe(*, endpoint: str, model: str, key_env: str, extra_body: dict, mode: str) -> dict:
    command = [
        str(PYTHON),
        str(ROOT / "scripts" / "smoke_openai_compat_model.py"),
        "--endpoint",
        endpoint,
        "--model",
        model,
        "--key-env",
        key_env,
        "--extra-body",
        json.dumps(extra_body, separators=(",", ":")),
        "--mode",
        mode,
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=55,
        check=False,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"empty health-probe output for {model}/{mode}")
    payload = json.loads(lines[-1])
    if payload.get("model") != model:
        raise RuntimeError(f"health-probe exact-model failure for {model}/{mode}")
    valid = semantic_text_ack(model, payload) if mode == "text" else bool(payload.get("valid"))
    if not valid:
        raise RuntimeError(f"health-probe protocol failure for {model}/{mode}")
    payload["process_exit_code"] = completed.returncode
    payload["accepted_by_frozen_health_rule"] = True
    return payload


def health_gate(config: dict, output_path: Path) -> dict:
    agent = config["agent_model"]
    user = config["user_model"]
    rows = []
    for index in range(2):
        rows.append(
            {
                "role": "agent",
                "probe": index + 1,
                **probe(
                    endpoint=agent["endpoint"],
                    model=agent["wire_model"],
                    key_env=agent["key_env"],
                    extra_body=agent.get("extra_body") or {},
                    mode="text",
                ),
            }
        )
    rows.append(
        {
            "role": "agent",
            "probe": "tool",
            **probe(
                endpoint=agent["endpoint"],
                model=agent["wire_model"],
                key_env=agent["key_env"],
                extra_body=agent.get("extra_body") or {},
                mode="tool",
            ),
        }
    )
    for index in range(2):
        rows.append(
            {
                "role": "user",
                "probe": index + 1,
                **probe(
                    endpoint=user["endpoint"],
                    model=user["wire_model"],
                    key_env=user["key_env"],
                    extra_body=user.get("extra_body") or {},
                    mode="text",
                ),
            }
        )
    result = {
        "schema": "tau-crossmodel-condition-health-gate-v1",
        "completed_at": utc_now(),
        "passed": True,
        "probes": rows,
    }
    write_json(output_path, result)
    return result


__all__ = ["health_gate", "probe", "utc_now", "write_json"]
