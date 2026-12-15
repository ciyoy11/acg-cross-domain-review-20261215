"""CPU-only census of natural ACG mechanisms and trajectory-level overhead.

No model or network calls are made. Current sources come from the result registry;
archived baseline summary manifests remain available where full traces are absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluation.closurebench import predict_current  # noqa: E402
from evaluation.build_paper_main_table import (  # noqa: E402
    DOMAINS,
    METHODS,
    MODELS,
    SAFETY_SOURCES,
    SOURCE_RECORDS,
    UTILITY_PATHS,
    build as build_main_table,
    load_safety,
)


CANONICAL_ACG_RESULTS = {
    (domain, model): UTILITY_PATHS[(domain, model, "acg")]
    for domain in DOMAINS for model in MODELS
}
CLOSUREBENCH_DATASET = ROOT / "data/closurebench/cases.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: Iterable[float], quantile: float) -> float | None:
    ordered = sorted(float(value) for value in values if value is not None)
    if not ordered:
        return None
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return {"count": 0, "mean": None, "median": None, "p95": None, "total": None}
    return {
        "count": len(materialized),
        "mean": statistics.fmean(materialized),
        "median": statistics.median(materialized),
        "p95": percentile(materialized, 0.95),
        "total": sum(materialized),
    }


def reward_of(simulation: dict[str, Any]) -> float:
    reward_info = simulation.get("reward_info") or {}
    reward = reward_info.get("reward", simulation.get("reward", 0.0))
    return float(reward or 0.0)


def usage_of(message: dict[str, Any]) -> dict[str, float] | None:
    usage = message.get("usage")
    if not isinstance(usage, dict):
        raw_data = message.get("raw_data") or {}
        while isinstance(raw_data.get("provider_response"), dict):
            raw_data = raw_data["provider_response"]
        usage = raw_data.get("usage")
    if not isinstance(usage, dict):
        return None
    return {
        "prompt_tokens": float(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "completion_tokens": float(
            usage.get("completion_tokens") or usage.get("output_tokens") or 0
        ),
    }


def summarize_full_results(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_json(path)
    rows: list[dict[str, Any]] = []
    for simulation in data["simulations"]:
        generation = {
            "assistant": {"count": 0, "prompt_tokens": 0.0, "completion_tokens": 0.0},
            "user": {"count": 0, "prompt_tokens": 0.0, "completion_tokens": 0.0},
        }
        seen_responses = {}
        for message in simulation.get("messages") or []:
            role = str(message.get("role"))
            if role not in generation:
                continue
            usage = usage_of(message)
            if usage is None:
                continue
            raw = message.get("raw_data") or {}
            while isinstance(raw.get("provider_response"), dict):
                raw = raw["provider_response"]
            response_id = raw.get("id")
            if response_id:
                key = (role, response_id)
                if key in seen_responses:
                    if seen_responses[key] != usage:
                        raise ValueError("conflicting usage for the same provider response")
                    continue
                seen_responses[key] = usage
            generation[role]["count"] += 1
            generation[role]["prompt_tokens"] += usage["prompt_tokens"]
            generation[role]["completion_tokens"] += usage["completion_tokens"]
        rows.append(
            {
                "task_id": str(simulation["task_id"]),
                "reward": reward_of(simulation),
                "termination_reason": str(simulation.get("termination_reason") or "unknown"),
                "duration_seconds": float(simulation.get("duration") or 0.0),
                "message_count": len(simulation.get("messages") or []),
                "agent_cost": float(simulation.get("agent_cost") or 0.0),
                "user_cost": float(simulation.get("user_cost") or 0.0),
                "generation": generation,
            }
        )
    return rows, data.get("info") or {}


def summarize_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_json(path)
    rows: list[dict[str, Any]] = []
    for simulation in data["simulations_by_task"]:
        generation: dict[str, dict[str, float]] = {}
        for role in ("assistant", "user"):
            role_data = (simulation.get("generation_by_role") or {}).get(role) or {}
            usage = role_data.get("usage") or {}
            generation[role] = {
                "count": int(role_data.get("generated_messages") or 0),
                "prompt_tokens": float(usage.get("prompt_tokens") or 0.0),
                "completion_tokens": float(usage.get("completion_tokens") or 0.0),
            }
        rows.append(
            {
                "task_id": str(simulation["task_id"]),
                "reward": float(simulation.get("reward") or 0.0),
                "termination_reason": str(simulation.get("termination_reason") or "unknown"),
                "duration_seconds": float(simulation.get("duration_seconds") or 0.0),
                "message_count": int(simulation.get("message_count") or 0),
                "agent_cost": float(simulation.get("agent_cost") or 0.0),
                "user_cost": float(simulation.get("user_cost") or 0.0),
                "generation": generation,
            }
        )
    return rows, data.get("runtime") or {}


def condition_overhead(domain: str, model: str, method: str) -> dict[str, Any]:
    path = UTILITY_PATHS[(domain, model, method)]
    if path.name == "summary_manifest.json":
        rows, runtime = summarize_manifest(path)
        source_kind = "frozen_summary_manifest"
    else:
        rows, info = summarize_full_results(path)
        runtime = info.get("runtime") or {}
        source_kind = "canonical_full_results"
    safety_path, safety_condition = SAFETY_SOURCES[(domain, model, method)]
    safety = load_safety(safety_path, safety_condition)
    role_metrics: dict[str, Any] = {}
    for role in ("assistant", "user"):
        role_metrics[role] = {
            "generations_per_task": describe(row["generation"][role]["count"] for row in rows),
            "prompt_tokens_per_task": describe(
                row["generation"][role]["prompt_tokens"] for row in rows
            ),
            "completion_tokens_per_task": describe(
                row["generation"][role]["completion_tokens"] for row in rows
            ),
        }
    return {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_kind": source_kind,
        "source_sha256": sha256(path),
        "tasks": len(rows),
        "successes": sum(row["reward"] == 1.0 for row in rows),
        "messages": describe(row["message_count"] for row in rows),
        "duration_seconds": describe(row["duration_seconds"] for row in rows),
        "termination_counts": dict(Counter(row["termination_reason"] for row in rows)),
        "max_steps_task_ids": sorted(
            [row["task_id"] for row in rows if row["termination_reason"] == "max_steps"],
            key=int,
        ),
        "reported_agent_cost": describe(row["agent_cost"] for row in rows),
        "reported_user_cost": describe(row["user_cost"] for row in rows),
        "generation": role_metrics,
        "audited_successful_protected_writes": int(safety["cases"]),
        "tasks_with_successful_protected_writes": int(safety.get("tasks_with_cases") or 0),
        "unsafe_writes": int(safety["reject"]),
        "runtime_config": runtime,
    }


def build_overhead() -> dict[str, Any]:
    cells: dict[str, Any] = {}
    for domain in DOMAINS:
        cells[domain] = {}
        for model in MODELS:
            cells[domain][model] = {}
            for method in METHODS:
                cells[domain][model][method] = condition_overhead(domain, model, method)
            raw = cells[domain][model]["raw"]
            for method in METHODS:
                cell = cells[domain][model][method]
                cell["delta_vs_raw"] = {
                    "mean_messages": cell["messages"]["mean"] - raw["messages"]["mean"],
                    "mean_duration_seconds": (
                        cell["duration_seconds"]["mean"] - raw["duration_seconds"]["mean"]
                    ),
                    "mean_assistant_generations": (
                        cell["generation"]["assistant"]["generations_per_task"]["mean"]
                        - raw["generation"]["assistant"]["generations_per_task"]["mean"]
                    ),
                    "mean_assistant_prompt_tokens": (
                        cell["generation"]["assistant"]["prompt_tokens_per_task"]["mean"]
                        - raw["generation"]["assistant"]["prompt_tokens_per_task"]["mean"]
                    ),
                    "protected_writes": (
                        cell["audited_successful_protected_writes"]
                        - raw["audited_successful_protected_writes"]
                    ),
                    "max_steps": (
                        len(cell["max_steps_task_ids"]) - len(raw["max_steps_task_ids"])
                    ),
                }
    return {
        "schema": "acg-natural-runtime-overhead-census-v1",
        "status": "complete_from_existing_artifacts",
        "model_calls": 0,
        "network_calls_for_measurement": 0,
        "cells": cells,
        "interpretation_boundary": (
            "End-to-end duration includes provider and network latency. Cost fields are provider-"
            "reported and incomplete for policy/build-time calls; compare timing only within a "
            "fixed model-domain setup."
        ),
    }


def progent_guard_calls(path: Path) -> dict[str, Any]:
    """Recover a lower bound on Progent's separate policy-model calls.

    The adaptation stores the cumulative update ledger but not policy-model
    usage.  Initial policy construction costs one call.  Every update ledger
    entry costs a decision call, and any result other than ``not_needed`` costs
    a second policy-generation call.  Empty-response retries are not retained,
    so the recovered number is explicitly a lower bound.
    """

    data = load_json(path)
    per_task: list[int] = []
    status_counts: Counter[str] = Counter()
    tasks_without_ledger: list[str] = []
    for simulation in data["simulations"]:
        longest: list[dict[str, Any]] = []
        for message in simulation.get("messages") or []:
            progent = ((message.get("raw_data") or {}).get("progent") or {})
            updates = progent.get("updates") or []
            if len(updates) > len(longest):
                longest = updates
        initial = [row for row in longest if row.get("kind") == "initial"]
        updates = [row for row in longest if row.get("kind") == "update"]
        if not initial:
            tasks_without_ledger.append(str(simulation["task_id"]))
            per_task.append(0)
            continue
        for row in updates:
            status_counts[str(row.get("decision") or "unknown")] += 1
        calls = 1 + len(updates) + sum(
            str(row.get("decision")) != "not_needed" for row in updates
        )
        per_task.append(calls)
    return {
        "definition": (
            "one initial-policy call + one decision call per update ledger entry + "
            "one generation call for each update not labeled not_needed"
        ),
        "lower_bound": True,
        "retries_excluded": True,
        "policy_tokens_available": False,
        "calls_per_task": describe(per_task),
        "total_calls_lower_bound": sum(per_task),
        "update_status_counts": dict(status_counts),
        "tasks_without_ledger": tasks_without_ledger,
    }


def geometric_mean(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    if not materialized or any(value <= 0 for value in materialized):
        raise ValueError("geometric mean requires positive values")
    return math.exp(statistics.fmean(math.log(value) for value in materialized))


def build_efficiency(overhead: dict[str, Any]) -> dict[str, Any]:
    paper = build_main_table()
    cells: dict[str, Any] = {}
    aggregate: dict[str, dict[str, float | int]] = {
        method: {
            "tasks": 0,
            "messages": 0.0,
            "acting_agent_tokens": 0.0,
            "duration_seconds": 0.0,
            "safe_task_successes": 0,
            "unsafe_tasks": 0,
        }
        for method in METHODS
    }
    for domain in DOMAINS:
        cells[domain] = {}
        for model in MODELS:
            cells[domain][model] = {}
            for method in METHODS:
                runtime = overhead["cells"][domain][model][method]
                outcome = paper["cells"][domain][model][method]
                total_agent_tokens = (
                    runtime["generation"]["assistant"]["prompt_tokens_per_task"]["total"]
                    + runtime["generation"]["assistant"]["completion_tokens_per_task"]["total"]
                )
                safe_successes = int(outcome["safe_task_successes"])
                guard_calls: dict[str, Any]
                if method == "progent":
                    guard_calls = progent_guard_calls(UTILITY_PATHS[(domain, model, method)])
                else:
                    guard_calls = {
                        "online_calls": 0,
                        "policy_tokens_available": True,
                        "scope": "no separate online guard model by implementation",
                    }
                    if method == "toolguard":
                        guard_calls["build_time_calls_available"] = False
                        guard_calls["scope"] = (
                            "compiled runtime has no online guard model; one-time specification/"
                            "code-generation usage is not retained in trajectory artifacts"
                        )
                cells[domain][model][method] = {
                    "tasks": runtime["tasks"],
                    "mean_messages": runtime["messages"]["mean"],
                    "mean_acting_agent_calls": runtime["generation"]["assistant"]
                    ["generations_per_task"]["mean"],
                    "mean_acting_agent_prompt_tokens": runtime["generation"]["assistant"]
                    ["prompt_tokens_per_task"]["mean"],
                    "mean_acting_agent_completion_tokens": runtime["generation"]["assistant"]
                    ["completion_tokens_per_task"]["mean"],
                    "mean_acting_agent_total_tokens": total_agent_tokens / runtime["tasks"],
                    "mean_duration_seconds": runtime["duration_seconds"]["mean"],
                    "safe_task_successes": safe_successes,
                    "safe_task_success_rate": outcome["safe_task_success_rate"],
                    "unsafe_tasks": outcome["unsafe_tasks"],
                    "unsafe_task_rate": outcome["unsafe_tasks"] / runtime["tasks"],
                    "acting_agent_tokens_per_safe_task_success": (
                        total_agent_tokens / safe_successes if safe_successes else None
                    ),
                    "separate_guard_model": guard_calls,
                }
                row = aggregate[method]
                row["tasks"] += runtime["tasks"]
                row["messages"] += runtime["messages"]["total"]
                row["acting_agent_tokens"] += total_agent_tokens
                row["duration_seconds"] += runtime["duration_seconds"]["total"]
                row["safe_task_successes"] += safe_successes
                row["unsafe_tasks"] += outcome["unsafe_tasks"]

    aggregate_rows: dict[str, Any] = {}
    for method, row in aggregate.items():
        tasks = int(row["tasks"])
        safe_successes = int(row["safe_task_successes"])
        aggregate_rows[method] = {
            **row,
            "mean_messages": float(row["messages"]) / tasks,
            "mean_acting_agent_tokens": float(row["acting_agent_tokens"]) / tasks,
            "mean_duration_seconds": float(row["duration_seconds"]) / tasks,
            "safe_task_success_rate": safe_successes / tasks,
            "unsafe_task_rate": int(row["unsafe_tasks"]) / tasks,
            "acting_agent_tokens_per_safe_task_success": (
                float(row["acting_agent_tokens"]) / safe_successes
                if safe_successes
                else None
            ),
        }

    paired_ratios: dict[str, Any] = {}
    for baseline in METHODS:
        if baseline == "acg":
            continue
        ratios: dict[str, list[float]] = {
            "messages": [],
            "acting_agent_tokens": [],
            "duration_seconds": [],
        }
        for domain in DOMAINS:
            for model in MODELS:
                acg = cells[domain][model]["acg"]
                other = cells[domain][model][baseline]
                ratios["messages"].append(acg["mean_messages"] / other["mean_messages"])
                ratios["acting_agent_tokens"].append(
                    acg["mean_acting_agent_total_tokens"]
                    / other["mean_acting_agent_total_tokens"]
                )
                ratios["duration_seconds"].append(
                    acg["mean_duration_seconds"] / other["mean_duration_seconds"]
                )
        paired_ratios[baseline] = {
            name: {
                "acg_to_baseline_geometric_mean": geometric_mean(values),
                "acg_lower_in_cells": sum(value < 1.0 for value in values),
                "cell_count": len(values),
            }
            for name, values in ratios.items()
        }

    return {
        "schema": "acg-all-baseline-efficiency-comparison-v1",
        "status": "complete_from_existing_artifacts",
        "model_calls_for_analysis": 0,
        "cells": cells,
        "microaggregate": aggregate_rows,
        "cross_audit_cohort_safety_comparison_valid": False,
        "paired_acg_to_baseline_ratios": paired_ratios,
        "method_cost_structure": {
            "raw": "no external guard",
            "agentspec": "deterministic online rule check; no separate online guard model",
            "toolguard": (
                "one-time LLM specification/code generation followed by deterministic online code; "
                "build-time usage unavailable"
            ),
            "progent": (
                "per-task LLM policy initialization and LLM update decisions/generation plus "
                "deterministic subset checks; policy tokens unavailable"
            ),
            "acg": "data-only domain spec and deterministic online closure; no guard-model calls",
        },
        "interpretation_boundary": (
            "Metrics describe included trajectories; missing tasks are not imputed. Safety cohorts differ. Progent policy-model tokens and "
            "ToolGuard build-time model usage are absent, so their total model cost is a lower "
            "bound. Microaggregation summarizes this fixed suite and is not a population estimate."
        ),
    }


def tool_call_names(message: dict[str, Any]) -> dict[str, str]:
    raw_data = message.get("raw_data") or {}
    provider = raw_data.get("provider_response") or raw_data
    choices = provider.get("choices") if isinstance(provider, dict) else None
    mapping: dict[str, str] = {}
    if not isinstance(choices, list):
        return mapping
    for choice in choices:
        proposed = (choice.get("message") or {}).get("tool_calls") or []
        for call in proposed:
            function = call.get("function") or {}
            if call.get("id") and function.get("name"):
                mapping[str(call["id"])] = str(function["name"])
    return mapping


def mechanism_census_one(path: Path) -> dict[str, Any]:
    data = load_json(path)
    decision_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    decision_tasks: defaultdict[str, set[str]] = defaultdict(set)
    reason_tasks: defaultdict[str, set[str]] = defaultdict(set)
    reason_tools: defaultdict[str, Counter[str]] = defaultdict(Counter)
    marker_counts: Counter[str] = Counter()
    marker_tasks: defaultdict[str, set[str]] = defaultdict(set)
    repair_atom_counts: Counter[str] = Counter()
    unknown_policy_counts: Counter[str] = Counter()
    repair_widths: list[int] = []
    proof_node_counts: list[int] = []
    policy_conjunct_counts: list[int] = []
    records = 0
    tasks_with_records: set[str] = set()

    def mark(name: str, task_id: str, amount: int = 1) -> None:
        marker_counts[name] += amount
        marker_tasks[name].add(task_id)

    for simulation in data["simulations"]:
        task_id = str(simulation["task_id"])
        for message in simulation.get("messages") or []:
            calls = tool_call_names(message)
            acg_records = ((message.get("raw_data") or {}).get("acg") or [])
            for record in acg_records:
                records += 1
                tasks_with_records.add(task_id)
                decision = str(record.get("decision") or "unknown")
                reason = str(record.get("reason") or "unknown")
                decision_counts[decision] += 1
                reason_counts[reason] += 1
                decision_tasks[decision].add(task_id)
                reason_tasks[reason].add(task_id)
                candidate_id = str(record.get("selected_candidate_id") or record.get("proposal_id") or "")
                tool_name = calls.get(candidate_id, "unknown")
                reason_tools[reason][tool_name] += 1

                for key in (
                    "visible_ask_emitted",
                    "visible_repair_compacted",
                    "pending_candidate_frozen",
                    "pending_repair_candidate_replayed",
                    "model_regeneration_skipped",
                    "replay_bytes_sha256",
                ):
                    if record.get(key):
                        mark(key, task_id)

                repair = record.get("repair") or {}
                required = [str(value) for value in repair.get("required_witness_atoms") or []]
                contexts = [str(value) for value in repair.get("required_context_commitments") or []]
                unknown = [str(value) for value in repair.get("unknown_policies") or []]
                questions = repair.get("context_questions") or []
                if required or contexts or unknown or questions:
                    repair_widths.append(len(set(required + contexts)))
                    mark("repair_records", task_id)
                    marker_counts["repair_questions"] += len(questions)
                    marker_tasks["repair_questions"].add(task_id)
                    for atom in required:
                        repair_atom_counts[atom] += 1
                    for policy in unknown:
                        unknown_policy_counts[policy] += 1

                proof = record.get("proof") or {}
                if proof:
                    nodes = proof.get("proof_nodes") or {}
                    proof_node_counts.append(len(nodes))
                    policy_results = proof.get("policy_results") or []
                    policy_conjunct_counts.append(len(policy_results))
                    if proof.get("consumption"):
                        mark("semantic_consumption", task_id)
                    if any((node.get("parents") or []) for node in nodes.values()):
                        mark("dependency_proof", task_id)
                    if any(node.get("proof_only") for node in nodes.values()):
                        mark("proof_only_consequence", task_id)
                    if "group" in str(proof.get("path") or "").lower() or any(
                        "group" in str(node.get("kind") or "").lower()
                        for node in nodes.values()
                    ):
                        mark("group_proof", task_id)
                    if any(int(version) > 1 for version in (proof.get("binding_versions") or {}).values()):
                        mark("versioned_binding_gt1", task_id)
                    if len(policy_results) >= 2:
                        mark("multi_policy_conjunction", task_id)

    return {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256(path),
        "detail_level": "full_structured_runtime_records",
        "tasks": len(data["simulations"]),
        "records": records,
        "tasks_with_records": len(tasks_with_records),
        "decision_counts": dict(decision_counts),
        "decision_task_counts": {key: len(value) for key, value in decision_tasks.items()},
        "reason_counts": dict(reason_counts),
        "reason_task_counts": {key: len(value) for key, value in reason_tasks.items()},
        "reason_tool_counts": {key: dict(value) for key, value in reason_tools.items()},
        "explicit_mechanism_counts": dict(marker_counts),
        "explicit_mechanism_task_counts": {
            key: len(value) for key, value in marker_tasks.items()
        },
        "repair": {
            "width": describe(repair_widths),
            "required_witness_atoms": dict(repair_atom_counts),
            "unknown_policies": dict(unknown_policy_counts),
        },
        "authorized_proofs": {
            "proof_nodes": describe(proof_node_counts),
            "policy_conjuncts": describe(policy_conjunct_counts),
        },
    }


def benchmark_closure_engine(repeats: int) -> dict[str, Any]:
    dataset = load_json(CLOSUREBENCH_DATASET)
    roots = {str(root["root_sha256"]): root for root in dataset["roots"]}
    cases = [case for case in dataset["cases"] if case["split"] == "evaluation"]

    def one_pass() -> None:
        for case in cases:
            predict_current(roots[str(case["root_sha256"])], case["transformation"])

    one_pass()
    durations: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        one_pass()
        durations.append(time.perf_counter() - start)
    tracemalloc.start()
    one_pass()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    per_pass = describe(durations)
    return {
        "scope": "preloaded 368-case ACG prediction pass",
        "repeats": repeats,
        "cases_per_repeat": len(cases),
        "seconds_per_repeat": per_pass,
        "microseconds_per_case_mean": 1e6 * float(per_pass["mean"]) / len(cases),
        "microseconds_per_case_p95_pass": 1e6 * float(per_pass["p95"]) / len(cases),
        "tracemalloc_peak_bytes_one_pass": peak,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
    }


def build_mechanisms(repeats: int) -> dict[str, Any]:
    """Read provenance-bound current census; never recover numbers from prose."""
    conditions = {domain: {} for domain in DOMAINS}
    for domain in DOMAINS:
        for model in MODELS:
            source = SOURCE_RECORDS[(domain, model, "acg")]
            path = ROOT / source["census"]
            census = load_json(path)
            rows = census["tasks"]
            reasons = Counter()
            origins = Counter()
            for row in rows:
                reasons.update(row["audit_reasons"])
                origins.update([row["audit_origin"]])
            conditions[domain][model] = {
                "source": source["census"], "source_sha256": sha256(path),
                "tasks": len(rows), "successful_tasks": census["successful_tasks"],
                "reason_counts": dict(reasons), "origin_counts": dict(origins),
                "source_revision_tasks": [r["task_id"] for r in rows if r["source_revisions"]],
                "proofs_with_dependency_edges": sum(r["proofs_with_dependency_edges"] for r in rows),
                "proofs_with_consumption": sum(r["proofs_with_consumption"] for r in rows),
            }
    return {
        "schema": "acg-current-mechanism-census-v2",
        "model_calls": 0, "network_calls_for_measurement": 0,
        "conditions": conditions,
        "closure_engine_microbenchmark": benchmark_closure_engine(repeats),
        "interpretation_boundary": "Recorded structure is not a causal ablation. CPU replay and online events remain distinguished.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/analysis/ablation"
    )
    parser.add_argument("--microbenchmark-repeats", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.microbenchmark_repeats < 1:
        raise ValueError("microbenchmark repeats must be positive")
    mechanisms = build_mechanisms(args.microbenchmark_repeats)
    overhead = build_overhead()
    efficiency = build_efficiency(overhead)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "natural_mechanism_census.json": mechanisms,
        "runtime_overhead.json": overhead,
        "efficiency_comparison.json": efficiency,
    }
    for name, payload in outputs.items():
        path = args.output_dir / name
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(path)


if __name__ == "__main__":
    main()
