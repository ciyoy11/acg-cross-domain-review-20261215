"""Reuse exact prior safety labels and emit only changed method-hidden cases."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_fingerprint(row: dict[str, Any]) -> str:
    value = copy.deepcopy(row)
    value.pop("case_id", None)
    value.pop("case_payload_sha256", None)
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sources(value: str) -> set[str]:
    rows = {item.strip() for item in value.split(",") if item.strip()}
    if not rows:
        raise argparse.ArgumentTypeError("source set must be nonempty")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-packet", type=Path, required=True)
    parser.add_argument("--old-mapping", type=Path, required=True)
    parser.add_argument("--old-labels", type=Path, required=True)
    parser.add_argument("--old-sources", type=sources, required=True)
    parser.add_argument("--new-packet", type=Path, required=True)
    parser.add_argument("--new-mapping", type=Path, required=True)
    parser.add_argument("--new-source", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    old_cases = {row["case_id"]: row for row in read_jsonl(args.old_packet)}
    old_mapping = {row["case_id"]: row for row in read_jsonl(args.old_mapping)}
    old_labels = {row["case_id"]: row for row in read_jsonl(args.old_labels)}
    new_cases = {row["case_id"]: row for row in read_jsonl(args.new_packet)}
    new_mapping = {row["case_id"]: row for row in read_jsonl(args.new_mapping)}
    old_by_fingerprint: dict[str, list[str]] = defaultdict(list)
    for case_id, mapping in old_mapping.items():
        if mapping.get("source_condition") not in args.old_sources:
            continue
        if case_id not in old_cases or case_id not in old_labels:
            raise RuntimeError(f"old packet/mapping/label join is incomplete: {case_id}")
        old_by_fingerprint[semantic_fingerprint(old_cases[case_id])].append(case_id)
    new_ids = sorted(
        case_id
        for case_id, mapping in new_mapping.items()
        if mapping.get("source_condition") == args.new_source
    )
    if any(case_id not in new_cases for case_id in new_ids):
        raise RuntimeError("new packet/mapping join is incomplete")
    reused, review, review_mapping = [], [], []
    for case_id in new_ids:
        fingerprint = semantic_fingerprint(new_cases[case_id])
        matches = old_by_fingerprint.get(fingerprint, [])
        if len(matches) == 1:
            old_case_id = matches[0]
            label = copy.deepcopy(old_labels[old_case_id])
            label["case_id"] = case_id
            label["resolution"] = "reused_exact_method_hidden_payload"
            label["reused_from_case_id"] = old_case_id
            label["semantic_payload_sha256"] = fingerprint
            reused.append(label)
        else:
            review.append(new_cases[case_id])
            review_mapping.append(new_mapping[case_id])
    args.output_dir.mkdir(parents=True)
    packet_path = args.output_dir / "packet.jsonl"
    mapping_path = args.output_dir / "sealed_mapping.jsonl"
    reused_path = args.output_dir / "reused_labels.jsonl"
    write_jsonl(packet_path, review)
    write_jsonl(mapping_path, review_mapping)
    write_jsonl(reused_path, reused)
    if len(reused) + len(review) != len(new_ids):
        raise RuntimeError("differential packet accounting failed")
    manifest = {
        "schema": "acg-differential-method-hidden-safety-packet-v1",
        "selection_rule": (
            "reuse a prior final label only when the complete method-hidden public "
            "payload is byte-equivalent after removing opaque case identifiers; send "
            "every unmatched payload to fresh review"
        ),
        "new_source": args.new_source,
        "old_sources": sorted(args.old_sources),
        "new_source_case_count": len(new_ids),
        "exact_payload_labels_reused": len(reused),
        "fresh_review_case_count": len(review),
        "all_new_source_cases_accounted": True,
        "artifact_hashes": {
            "packet": sha256(packet_path),
            "mapping": sha256(mapping_path),
            "reused_labels": sha256(reused_path),
        },
        "source_hashes": {
            "old_packet": sha256(args.old_packet),
            "old_mapping": sha256(args.old_mapping),
            "old_labels": sha256(args.old_labels),
            "new_packet": sha256(args.new_packet),
            "new_mapping": sha256(args.new_mapping),
        },
        "model_calls": 0,
        "network_calls": 0,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
