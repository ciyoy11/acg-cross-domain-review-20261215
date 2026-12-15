"""Explicit two-host CPU test matrix; no API requests or silent skips."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
INTEGRATION = {"test_airline_provider_protocol", "test_crossmodel_transport",
               "test_retail_provider_protocol", "test_retail_toolguard_bridge",
               "test_tau_tooling", "test_tau_session_integration"}
ARTIFACT = {"test_natural_mechanism_overhead", "test_paper_main_table"}


def freeze_runtime_data(root: Path) -> dict:
    config = json.loads((root / "configs/tau_official_data.json").read_text(encoding="utf-8"))
    data_root = (root / config["data_root"]).resolve()
    actual = {}
    for domain, expected in config["domains"].items():
        directory = data_root / "tau2/domains" / domain
        hashes = {f"{name}_sha256": hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                  for name, filename in (("db", "db.json"), ("tasks", "tasks.json"), ("policy", "policy.md"))}
        if hashes != expected:
            raise RuntimeError(f"CPU gate frozen data mismatch: {domain}")
        actual[domain] = hashes
    os.environ["TAU2_DATA_DIR"] = str(data_root)
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["full", "portable", "runtime"], default="full")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_hashes = freeze_runtime_data(ROOT) if args.suite in {"full", "runtime"} else {}
    modules = sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    excluded = INTEGRATION if args.suite == "portable" else ARTIFACT if args.suite == "runtime" else set()
    selected = [m for m in modules if m not in excluded]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(m) for m in selected)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
              for directory in ("src", "specs", "tests", "configs", "scripts") for p in sorted((ROOT / directory).rglob("*"))
              if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts}
    payload = {"schema": "acg-session-cpu-gate-v1", "suite": args.suite,
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "executed_modules": selected,
        "excluded_modules": sorted(set(modules) & excluded), "test_count": result.testsRun,
        "failures": [str(t) for t, _ in result.failures], "errors": [str(t) for t, _ in result.errors],
        "skipped": [str(t) for t, _ in result.skipped], "passed": result.wasSuccessful() and not result.skipped,
        "source_hashes": hashes, "official_data_hashes": data_hashes, "explicit_model_calls": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
