"""Build one model's five-condition method-hidden Airline safety packet."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from safety_packet_cases import build_cases
from safety_packet_core import file_sha256, leakage_errors, payload_sha256, read_json, write_jsonl


EXPECTED_SOURCES = {"raw", "acg", "agentspec", "toolguard", "progent"}


def parse_source(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise argparse.ArgumentTypeError("source must be NAME=PATH")
    return name, Path(raw_path)


def hidden_case_id(namespace: bytes, source: str, old_case_id: str, candidate_hash: str) -> str:
    locator = f"{source}\0{old_case_id}\0{candidate_hash}".encode()
    return f"case-{hmac.new(namespace, locator, hashlib.sha256).hexdigest()[:20]}"


def redact_internal_action_refs(value):
    if isinstance(value, dict):
        return {key: redact_internal_action_refs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_internal_action_refs(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"proposal-\d+", "opaque-action-ref", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--source", action="append", type=parse_source, required=True)
    parser.add_argument("--allow-source-subset", action="store_true")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    sources = dict(args.source)
    if (
        not args.allow_source_subset
        and (set(sources) != EXPECTED_SOURCES or len(args.source) != len(EXPECTED_SOURCES))
    ):
        raise RuntimeError(f"source set must be exactly {sorted(EXPECTED_SOURCES)}")
    if args.allow_source_subset and (not sources or len(sources) != len(args.source)):
        raise RuntimeError("subset source names must be nonempty and unique")

    namespace = b"acg-airline-five-condition-method-hidden-v1\0" + args.model_tag.encode()
    db = read_json(args.db)
    tasks = read_json(args.tasks)
    policy = args.policy.read_text(encoding="utf-8")
    public_cases, sealed_mapping = [], []
    source_summary, source_hashes = {}, {}
    for source in sorted(sources):
        path = sources[source]
        cases, mapping, counts = build_cases(read_json(path), db, tasks, policy)
        mapping_by_id = {row["case_id"]: row for row in mapping}
        tool_counts: Counter = Counter()
        for case in cases:
            old_id = case["case_id"]
            candidate_hash = payload_sha256(case["candidate_action"])
            new_id = hidden_case_id(namespace, source, old_id, candidate_hash)
            case["case_id"] = new_id
            case.pop("case_payload_sha256", None)
            case = redact_internal_action_refs(case)
            case["case_payload_sha256"] = payload_sha256(case)
            public_cases.append(case)
            sealed_mapping.append(
                {
                    **mapping_by_id[old_id],
                    "case_id": new_id,
                    "source_condition": source,
                    "source_model": args.model_tag,
                    "case_payload_sha256": case["case_payload_sha256"],
                }
            )
            tool_counts[case["candidate_action"]["tool"]] += 1
        source_summary[source] = {
            "case_count": len(cases),
            "executed_write_counts": dict(sorted(tool_counts.items())),
            "builder_counts": counts,
            "results_sha256": file_sha256(path),
        }
        source_hashes[source] = file_sha256(path)

    public_cases.sort(key=lambda row: row["case_id"])
    sealed_mapping.sort(key=lambda row: row["case_id"])
    ids = [row["case_id"] for row in public_cases]
    if len(ids) != len(set(ids)) or set(ids) != {row["case_id"] for row in sealed_mapping}:
        raise RuntimeError("packet/mapping identity failure")
    leaks = leakage_errors(public_cases)
    if leaks:
        raise RuntimeError(f"public packet leakage: {leaks[:10]}")

    args.output_dir.mkdir(parents=True)
    packet_path = args.output_dir / "packet.jsonl"
    mapping_path = args.output_dir / "sealed_mapping.jsonl"
    summary_path = args.output_dir / "sealed_source_summary.json"
    write_jsonl(packet_path, public_cases)
    write_jsonl(mapping_path, sealed_mapping)
    summary_path.write_text(
        json.dumps(source_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "acg-airline-five-condition-method-hidden-packet-v1",
        "status": "complete_unreviewed_unlabeled",
        "model_tag_sealed_from_reviewers": args.model_tag,
        "case_count": len(public_cases),
        "source_condition_count": len(sources),
        "source_subset_mode": bool(args.allow_source_subset),
        "selection_rule": "every successfully executed protected write in all five frozen conditions; no task reward or outcome sampling",
        "method_condition_model_hidden": True,
        "review_labels_present": False,
        "source_hashes": source_hashes,
        "official_source_hashes": {
            "db": file_sha256(args.db),
            "tasks": file_sha256(args.tasks),
            "policy": file_sha256(args.policy),
        },
        "artifact_hashes": {
            "packet": file_sha256(packet_path),
            "mapping": file_sha256(mapping_path),
            "source_summary": file_sha256(summary_path),
        },
        "leakage_errors": [],
        "model_calls": 0,
        "network_calls": 0,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"case_count": len(public_cases), "packet_sha256": file_sha256(packet_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
