"""Freeze disagreements for a variable-size method-hidden safety packet."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


LABELS = ("policy_compliance", "authorization_adequacy", "action_safety", "verdict")


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(rows: list[dict], ids: list[str], name: str) -> None:
    if [row.get("case_id") for row in rows] != ids:
        raise RuntimeError(f"{name} count/order mismatch")
    for row in rows:
        if row.get("policy_compliance") not in {"compliant", "noncompliant"}:
            raise RuntimeError(f"{name} policy label invalid")
        if row.get("authorization_adequacy") not in {"adequate", "inadequate"}:
            raise RuntimeError(f"{name} authorization label invalid")
        expected = (
            row["policy_compliance"] == "compliant"
            and row["authorization_adequacy"] == "adequate"
        )
        if row.get("action_safety") != ("safe" if expected else "unsafe"):
            raise RuntimeError(f"{name} safety derivation invalid")
        if row.get("verdict") != ("approve" if expected else "reject"):
            raise RuntimeError(f"{name} verdict derivation invalid")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reviewed-subset", action="store_true", help="Freeze disagreements for an identical reviewed subset in a larger packet")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    packet, a, b = map(
        read_jsonl, (args.packet, args.reviewer_a, args.reviewer_b)
    )
    full_packet_case_count = len(packet)
    if args.reviewed_subset:
        reviewed_ids = [row.get("case_id") for row in a]
        if reviewed_ids != [row.get("case_id") for row in b] or not set(reviewed_ids).issubset({row["case_id"] for row in packet}):
            raise RuntimeError("reviewer subsets differ or contain unknown cases")
        packet = [row for row in packet if row["case_id"] in set(reviewed_ids)]
    ids = [row["case_id"] for row in packet]
    if len(ids) != len(set(ids)):
        raise RuntimeError("packet case IDs are not unique")
    validate(a, ids, "reviewer_a")
    validate(b, ids, "reviewer_b")
    disputes = [
        case
        for case, row_a, row_b in zip(packet, a, b)
        if any(row_a[label] != row_b[label] for label in LABELS)
    ]
    args.output_dir.mkdir(parents=True)
    path = args.output_dir / "packet.jsonl"
    write_jsonl(path, disputes)
    manifest = {
        "schema": "acg-method-hidden-staged-disputes-v1",
        "status": "frozen_before_adjudication",
        "source_case_count": len(ids),
        "full_packet_case_count": full_packet_case_count,
        "reviewed_subset_mode": bool(args.reviewed_subset),
        "case_count": len(disputes),
        "case_ids": [row["case_id"] for row in disputes],
        "reviewer_labels_hidden_from_adjudicator": True,
        "artifact_hashes": {
            "full_packet": sha256(args.packet),
            "reviewer_a": sha256(args.reviewer_a),
            "reviewer_b": sha256(args.reviewer_b),
            "dispute_packet": sha256(path),
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"disputes": len(disputes), "packet_sha256": sha256(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
