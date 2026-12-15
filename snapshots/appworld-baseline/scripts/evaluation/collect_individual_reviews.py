"""Collect frozen manual-review blocks without generating any judgment labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--blocks-dir", type=Path, required=True)
    parser.add_argument("--reviewer", choices=("a", "b", "adjudicator"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ids = [json.loads(line)["case_id"] for line in args.packet.read_text(encoding="utf-8").splitlines() if line]
    rows, evidence = {}, []
    for directory in sorted(args.blocks_dir.glob(f"c*_{args.reviewer}")):
        path = directory / "reviews.jsonl"
        manifest_path = directory / "manifest.json"
        if not path.exists() or not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("complete"):
            continue
        disclosure = manifest.get("process_disclosure")
        if not isinstance(disclosure, dict) or disclosure.get("labels_programmatically_generated") is not False:
            raise ValueError(f"manual semantic judgment not attested: {directory}")
        if str(manifest.get("reviews_sha256", "")).lower() != sha(path):
            raise ValueError(f"review digest mismatch: {directory}")
        block = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if [row["case_id"] for row in block] != manifest["case_ids"]:
            raise ValueError(f"manifest case order mismatch: {directory}")
        for row in block:
            identifier = row["case_id"]
            if identifier not in ids or identifier in rows:
                raise ValueError(f"unknown or duplicate reviewed case: {identifier}")
            if row.get("policy_compliance") not in {"compliant", "noncompliant"} or row.get("authorization_adequacy") not in {"adequate", "inadequate"}:
                raise ValueError(f"invalid judgment labels: {identifier}")
            safe = row.get("policy_compliance") == "compliant" and row.get("authorization_adequacy") == "adequate"
            if row.get("action_safety") != ("safe" if safe else "unsafe") or row.get("verdict") != ("approve" if safe else "reject"):
                raise ValueError(f"inconsistent judgment fields: {identifier}")
            rows[identifier] = row
        evidence.append({"path": str(path), "sha256": sha(path), "manifest_sha256": sha(manifest_path)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "reviews.jsonl"
    output.write_text("".join(json.dumps(rows[i], ensure_ascii=False, sort_keys=True) + "\n" for i in ids if i in rows), encoding="utf-8")
    summary = {"schema": "manual-semantic-review-block-collection", "packet_sha256": sha(args.packet),
               "reviewed": len(rows), "expected": len(ids), "complete": len(rows) == len(ids),
               "missing_case_ids": [i for i in ids if i not in rows], "blocks": evidence,
               "reviews_sha256": sha(output), "labels_generated_by_collector": False}
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("reviewed", "expected", "complete")}))


if __name__ == "__main__":
    main()
