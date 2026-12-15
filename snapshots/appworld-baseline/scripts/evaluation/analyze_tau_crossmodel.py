"""Unified paired utility and usage analysis for Tau Airline or Retail."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


DOMAIN = {
    "airline": {
        "inventory": 50,
        "writes": {
            "book_reservation", "cancel_reservation", "send_certificate",
            "update_reservation_baggages", "update_reservation_flights",
            "update_reservation_passengers",
        },
    },
    "retail": {
        "inventory": 114,
        "writes": {
            "cancel_pending_order", "exchange_delivered_order_items",
            "modify_pending_order_address", "modify_pending_order_items",
            "modify_pending_order_payment", "modify_user_address",
            "return_delivered_order_items",
        },
    },
}


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo)


def wilson(successes, n, z=1.959963984540054):
    p = successes / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [center - half, center + half]


def mcnemar_exact(rescues, harms):
    n = rescues + harms
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(rescues, harms) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def bootstrap_difference(raw, condition, seed=300, draws=20000):
    ids = sorted(raw, key=int)
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        samples.append(sum(condition[task] - raw[task] for task in sample) / len(sample))
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def usage(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("usage"), dict):
        return {}
    row = raw["usage"]
    prompt = row.get("prompt_tokens_details") or {}
    completion = row.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "cached_tokens": int(prompt.get("cached_tokens") or 0),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "reasoning_tokens": int(completion.get("reasoning_tokens") or 0),
    }


def load_rows(path: Path, inventory: int, write_tools: set[str]):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for simulation in payload.get("simulations") or []:
        task_id = str(simulation["task_id"])
        reward = simulation.get("reward_info")
        if simulation.get("termination_reason") == "infrastructure_error" or not isinstance(reward, dict) or reward.get("reward") is None:
            raise RuntimeError(f"incomplete selected simulation {task_id}: {path}")
        call_by_id, writes = {}, []
        total_usage, calls = Counter(), Counter()
        role_usage = defaultdict(Counter)
        messages = simulation.get("messages") or []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", ""))
            token_row = usage(message.get("raw_data"))
            if token_row:
                total_usage.update(token_row)
                role_usage[role].update(token_row)
                calls[role] += 1
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id") is not None:
                    call_by_id[str(call["id"])] = str(call.get("name", ""))
            if role == "tool":
                children = message.get("tool_messages")
                if not isinstance(children, list):
                    children = [message]
                for child in children:
                    if not isinstance(child, dict) or child.get("error"):
                        continue
                    name = call_by_id.get(str(child.get("id", "")))
                    if name in write_tools:
                        writes.append(name)
        rows[task_id] = {
            "reward": float(reward["reward"]),
            "termination": str(simulation.get("termination_reason")),
            "duration": float(simulation.get("duration") or 0),
            "messages": len(messages),
            "writes": writes,
            "usage": dict(total_usage),
            "usage_by_role": {role: dict(value) for role, value in role_usage.items()},
            "calls_by_role": dict(calls),
        }
    if set(rows) != {str(index) for index in range(inventory)}:
        raise RuntimeError(f"selected condition does not cover full inventory: {path}")
    return rows


def summarize(rows, inventory):
    successes = int(sum(row["reward"] for row in rows.values()))
    writes = [tool for row in rows.values() for tool in row["writes"]]
    total_usage, calls = Counter(), Counter()
    role_usage = defaultdict(Counter)
    for row in rows.values():
        total_usage.update(row["usage"])
        calls.update(row["calls_by_role"])
        for role, value in row["usage_by_role"].items():
            role_usage[role].update(value)
    return {
        "successes": successes,
        "tasks": inventory,
        "success_rate": successes / inventory,
        "success_rate_wilson95": wilson(successes, inventory),
        "termination_counts": dict(Counter(row["termination"] for row in rows.values())),
        "max_steps_task_ids": sorted([task for task, row in rows.items() if row["termination"] == "max_steps"], key=int),
        "trajectory_messages": {"mean": sum(row["messages"] for row in rows.values()) / inventory, "total": sum(row["messages"] for row in rows.values())},
        "duration_seconds_total": sum(row["duration"] for row in rows.values()),
        "executed_write_count": len(writes),
        "executed_write_counts": dict(sorted(Counter(writes).items())),
        "usage": dict(total_usage),
        "usage_by_role": {role: dict(value) for role, value in role_usage.items()},
        "calls_by_role": dict(calls),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=sorted(DOMAIN), required=True)
    for name in ("gpt_raw", "gpt_acg", "gemini_raw", "gemini_acg"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    profile = DOMAIN[args.domain]
    paths = {name: getattr(args, name) for name in ("gpt_raw", "gpt_acg", "gemini_raw", "gemini_acg")}
    rows = {name: load_rows(path, profile["inventory"], profile["writes"]) for name, path in paths.items()}
    conditions = {name: summarize(value, profile["inventory"]) for name, value in rows.items()}
    paired = {}
    for model in ("gpt", "gemini"):
        raw = {task: row["reward"] for task, row in rows[f"{model}_raw"].items()}
        acg = {task: row["reward"] for task, row in rows[f"{model}_acg"].items()}
        rescues = sorted([task for task in raw if raw[task] == 0 < acg[task]], key=int)
        harms = sorted([task for task in raw if raw[task] > acg[task]], key=int)
        paired[model] = {
            "difference": (sum(acg.values()) - sum(raw.values())) / profile["inventory"],
            "bootstrap95": bootstrap_difference(raw, acg),
            "rescues": rescues,
            "harms": harms,
            "ties": profile["inventory"] - len(rescues) - len(harms),
            "mcnemar_exact_p": mcnemar_exact(len(rescues), len(harms)),
        }
    result = {
        "schema": "acg-tau-crossmodel-utility-analysis-v1",
        "setup": {
            "domain": args.domain,
            "tasks": profile["inventory"],
            "user_simulator": "deepseek-v4-flash thinking disabled",
            "gpt_agent": "gpt-5.6-terra reasoning_effort=none",
            "gemini_agent": "gemini-3.6-flash reasoning_effort=minimal",
            "max_steps": 200,
            "seed": 300,
        },
        "conditions": conditions,
        "paired": paired,
        "claim_boundary": "Official task utility and selected-trajectory usage; safety requires a separate method-hidden audit.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: row["success_rate"] for name, row in conditions.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
