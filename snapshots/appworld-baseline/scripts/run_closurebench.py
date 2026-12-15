"""Replay the frozen 368-case ClosureBench evaluation on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluation.closurebench import evaluate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "closurebench" / "cases.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "closurebench.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "mechanism" / "closurebench",
    )
    args = parser.parse_args()
    predictions, metrics = evaluate_dataset(args.dataset, args.config)
    if metrics["root_count"] != 23 or metrics["case_count"] != 368:
        raise RuntimeError("ClosureBench scope mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("predictions.json", predictions), ("metrics.json", metrics)):
        (args.output / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"root_count": 23, "case_count": 368, "status": "pass"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
