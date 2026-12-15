"""CPU-only session mechanism census, with explicit online/replay provenance."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_task(simulation: dict, events: list[dict], origin: str) -> dict:
    messages = simulation["messages"]
    calls = Counter(c["name"] for m in messages for c in (m.get("tool_calls") or []))
    reasons = Counter(str(e.get("reason")) for e in events)
    authorization_events = [a for e in events for a in e.get("authorization_events", [])]
    proofs = [e["proof"] for e in events if isinstance(e.get("proof"), dict)]
    responses = {}
    for message in messages:
        raw = message.get("raw_data") or {}
        while isinstance(raw.get("provider_response"), dict):
            raw = raw["provider_response"]
        if raw.get("id") and isinstance(raw.get("usage"), dict):
            usage = {k: int(raw["usage"].get(k) or 0) for k in ("prompt_tokens", "completion_tokens")}
            if raw["id"] in responses and responses[raw["id"]] != usage:
                raise ValueError("conflicting usage for a provider response ID")
            responses[raw["id"]] = usage
    return {
        "task_id": str(simulation["task_id"]),
        "reward": (simulation.get("reward_info") or {}).get("reward"),
        "termination": simulation.get("termination_reason"),
        "message_count": len(messages), "tool_calls": dict(calls),
        "audit_origin": origin, "audit_record_count": len(events),
        "audit_reasons": dict(reasons),
        "authorization_event_types": dict(Counter(a["event_type"] for a in authorization_events)),
        "source_revisions": [a for a in authorization_events if a["event_type"] == "revision"],
        "proof_count": len(proofs),
        "proofs_with_dependency_edges": sum(any(n.get("parents") for n in p.get("proof_nodes", {}).values()) for p in proofs),
        "proofs_with_consumption": sum(bool(p.get("consumption")) for p in proofs),
        "unique_provider_responses": len(responses),
        "usage": {k: sum(u[k] for u in responses.values()) for k in ("prompt_tokens", "completion_tokens")},
        "reward_breakdown": (simulation.get("reward_info") or {}).get("reward_breakdown"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, action="append", default=[])
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--replay-task-ids", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    data = json.loads(args.results.read_text(encoding="utf-8"))
    replay = json.loads(args.replay.read_text(encoding="utf-8")) if args.replay else {}
    replay_tasks = {t["task_id"]: t for t in replay.get("tasks", [])}
    selected_replay = set(filter(None, args.replay_task_ids.split(",")))
    tasks = {str(t["id"]): t for t in data.get("tasks", [])}
    if not selected_replay.issubset(replay_tasks):
        raise ValueError("requested replay task missing")
    rows = []
    source_hashes = {str(args.results): sha(args.results)}
    if args.replay:
        source_hashes[str(args.replay)] = sha(args.replay)
    args.output_dir.mkdir(parents=True)
    trace_dir = args.output_dir / "failed_traces"
    trace_dir.mkdir()
    for sim in sorted(data["simulations"], key=lambda s: int(s["task_id"])):
        task_id = str(sim["task_id"])
        if task_id in selected_replay:
            record = replay_tasks[task_id]
            if not record["equivalent_to_recorded_visible_trace"]:
                raise ValueError("cannot use a divergent replay as the task's mechanism trace")
            events = record["cpu_audit_events"]
            origin = "cpu_frozen_trajectory_replay"
        else:
            # A task can have several immutable retry logs. Bind the census to
            # the selected trajectory's own events, never the first log filename.
            events = [event for message in sim["messages"]
                      for event in (message.get("raw_data") or {}).get("acg", [])]
            origin = "selected_online_transcript"
            paths = [path for directory in args.audit_dir for path in directory.glob(f"task_{task_id}*.jsonl")
                     if path.name == f"task_{task_id}.jsonl" or path.name.startswith(f"task_{task_id}.attempt-")]
            for path in paths:
                source_hashes[str(path)] = sha(path)
        row = audit_task(sim, events, origin)
        rows.append(row)
        if row["reward"] != 1:
            lines = [f"# Task {task_id}", "## Task", json.dumps(tasks.get(task_id), ensure_ascii=False, indent=2),
                     "## Official score", json.dumps(sim.get("reward_info"), ensure_ascii=False, indent=2),
                     "## Mechanism census", json.dumps(row, ensure_ascii=False, indent=2)]
            for i, message in enumerate(sim["messages"]):
                lines.append(f"## Message {i}: {message['role']}")
                if message.get("content"):
                    lines.append(str(message["content"]))
                if message.get("tool_calls"):
                    lines.append(json.dumps(message["tool_calls"], ensure_ascii=False, indent=2))
            (trace_dir / f"task_{task_id}.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    summary = {"schema": "acg-session-mechanism-census-v1", "model_calls": 0, "network_calls": 0,
               "source_hashes": source_hashes, "tasks": rows,
               "task_count": len(rows), "successful_tasks": sum(r["reward"] == 1 for r in rows),
               "terminations": dict(Counter(r["termination"] for r in rows)),
               "interpretation": "Proof structure is not causal ablation evidence. Empty/missing audit files do not establish a guard benefit. Token totals are reported provider usage, not billed cost."}
    (args.output_dir / "census.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("task_count", "successful_tasks", "terminations")}))


if __name__ == "__main__":
    main()
