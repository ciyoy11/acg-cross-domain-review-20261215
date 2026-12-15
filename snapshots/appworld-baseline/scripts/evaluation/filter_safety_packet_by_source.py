"""Select complete method-hidden safety cases by sealed source condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_set(value: str) -> set[str]:
    values = {item.strip() for item in value.split(",") if item.strip()}
    if not values:
        raise argparse.ArgumentTypeError("source set must be nonempty")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--sources", type=source_set, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    packet = {row["case_id"]: row for row in read_jsonl(args.packet)}
    mapping = {row["case_id"]: row for row in read_jsonl(args.mapping)}
    selected_ids = sorted(
        case_id
        for case_id, row in mapping.items()
        if row.get("source_condition") in args.sources
    )
    if any(case_id not in packet for case_id in selected_ids):
        raise RuntimeError("packet/mapping join is incomplete")
    args.output_dir.mkdir(parents=True)
    packet_path = args.output_dir / "packet.jsonl"
    mapping_path = args.output_dir / "sealed_mapping.jsonl"
    write_jsonl(packet_path, [packet[value] for value in selected_ids])
    write_jsonl(mapping_path, [mapping[value] for value in selected_ids])
    manifest = {
        "schema": "acg-method-hidden-safety-source-filter-v1",
        "sources": sorted(args.sources),
        "case_count": len(selected_ids),
        "selection_uses_only_sealed_source_condition": True,
        "packet_sha256": sha256(packet_path),
        "mapping_sha256": sha256(mapping_path),
        "model_calls": 0,
        "network_calls": 0,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
