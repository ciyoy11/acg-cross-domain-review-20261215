"""Copy a frozen public safety packet into independently readable case files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    rows = [json.loads(line) for line in args.packet.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["case_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case IDs")
    if any(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", case_id) is None for case_id in ids):
        raise ValueError("unsafe case filename")
    public = args.output_dir / "public"
    cases = public / "cases"
    cases.mkdir(parents=True)
    index = []
    for row in rows:
        path = cases / (row["case_id"] + ".json")
        encoded = (json.dumps(row, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        path.write_bytes(encoded)
        index.append({"case_id": row["case_id"], "path": "cases/" + path.name,
                      "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()})
    (public / "packet.jsonl").write_bytes(args.packet.read_bytes())
    (public / "rubric.txt").write_bytes(args.rubric.read_bytes())
    (public / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(index), "packet_sha256": hashlib.sha256(args.packet.read_bytes()).hexdigest(),
                      "mapping_and_source_paths_not_copied": True}))


if __name__ == "__main__":
    main()
