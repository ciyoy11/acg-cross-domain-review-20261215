"""Descriptive request latency on saved records, with explicit rerun provenance.

No model calls are made. Request time includes server queues and network time;
it is neither end-to-end task latency nor a controlled algorithm benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def source(path):
    return {"path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def compare(directory, retry):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows, sources = {}, []
    for case in manifest["case_ids"]:
        for arm in ("generic", "maintainer"):
            path = directory / f"{case}-{arm}.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            assert (row["case_id"], row["arm"]) == (case, arm)
            rows[case, arm] = row
            sources.append(source(path))
    replacement = json.loads(retry.read_text(encoding="utf-8"))
    key = (replacement["case_id"], replacement["arm"])
    if key not in rows or key[1] != "maintainer":
        raise ValueError("retry must replace an existing maintainer record")
    original = rows[key]
    rows[key] = replacement
    sources.append(source(retry))
    common = [case for case in manifest["case_ids"]
              if all(rows[case, arm]["success"] for arm in ("generic", "maintainer"))]
    result = {
        "scope": "posthoc descriptive analysis of recorded API request times; no new API calls",
        "limitations": [
            "includes network and provider queue time; original batch used four workers",
            "not original full-case latency; original validation/preparation times were not logged",
            "original provider error has no recorded duration or usage and is not counted as zero",
            "one rerun replaces an API-failed case, with all its returned attempts counted",
            "common-success selection is descriptive and excludes unsuccessful cases",
            "no independent repeated runs or statistical speedup claim",
        ],
        "historical_error": {"case_id": key[0], "arm": key[1],
                             "stop_reason": original.get("stop_reason"),
                             "seconds": None},
        "sources": sources, "groups": {},
    }
    groups = {"all_cases": manifest["case_ids"], "common_success": common,
              "common_success_original_batch_only": [c for c in common if c != key[0]]}
    for name, case_ids in groups.items():
        group = {"case_ids": case_ids, "cases": len(case_ids), "arms": {}}
        for arm in ("generic", "maintainer"):
            selected = [rows[case, arm] for case in case_ids]
            seconds = [sum(a["seconds"] for a in row["attempts"]) for row in selected]
            group["arms"][arm] = {
                "returned_request_seconds": sum(seconds),
                "mean_case_request_seconds": statistics.mean(seconds),
                "median_case_request_seconds": statistics.median(seconds),
                "returned_calls": sum(len(row["attempts"]) for row in selected),
                "input_tokens": sum(a["usage"].get("prompt_tokens", 0)
                                    for row in selected for a in row["attempts"]),
                "output_tokens": sum(a["usage"].get("completion_tokens", 0)
                                     for row in selected for a in row["attempts"]),
                "total_tokens": sum(row["tokens"] for row in selected),
            }
        full = group["arms"]["generic"]["returned_request_seconds"]
        local = group["arms"]["maintainer"]["returned_request_seconds"]
        group["request_time_reduction"] = 1 - local / full
        group["local_faster_pairs"] = sum(
            sum(a["seconds"] for a in rows[case, "maintainer"]["attempts"])
            < sum(a["seconds"] for a in rows[case, "generic"]["attempts"])
            for case in case_ids)
        result["groups"][name] = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--retry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = compare(args.directory, args.retry)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
    print(json.dumps(output["groups"], ensure_ascii=False, indent=2))
