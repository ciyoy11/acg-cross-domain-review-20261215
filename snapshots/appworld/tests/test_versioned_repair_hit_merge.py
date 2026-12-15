from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "merge_tau_versioned_repair_hits",
    ROOT / "scripts" / "merge_tau_versioned_repair_hits.py",
)
MERGER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MERGER)


def simulation(task_id: str, reward: float, marker: str) -> dict:
    return {
        "task_id": task_id,
        "termination_reason": "user_stop",
        "reward_info": {"reward": reward},
        "messages": [{"role": "assistant", "content": marker}],
    }


class VersionedRepairHitMergeTests(unittest.TestCase):
    def test_only_preregistered_task_is_replaced_even_when_reward_is_lower(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.json"
            replacement_path = root / "replacement.json"
            equivalence_path = root / "equivalence.json"
            output = root / "merged"
            base = {
                "simulations": [
                    simulation("0", 1.0, "base-0"),
                    simulation("1", 1.0, "base-1"),
                    simulation("2", 0.0, "base-2"),
                ]
            }
            replacement = {"simulations": [simulation("1", 0.0, "v131-1")]}
            base_path.write_text(json.dumps(base), encoding="utf-8")
            replacement_path.write_text(json.dumps(replacement), encoding="utf-8")
            equivalence_path.write_text(json.dumps({"passed": True}), encoding="utf-8")
            argv = [
                "merge_tau_versioned_repair_hits.py",
                "--inventory-size",
                "3",
                "--base",
                str(base_path),
                "--replacement",
                str(replacement_path),
                "--replacement-task-ids",
                "1",
                "--base-version",
                "v1.3",
                "--replacement-version",
                "v1.3.1",
                "--equivalence-record",
                str(equivalence_path),
                "--output-dir",
                str(output),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(MERGER.main(), 0)
            merged = json.loads((output / "results.json").read_text(encoding="utf-8"))
            by_task = {row["task_id"]: row for row in merged["simulations"]}
            self.assertEqual(by_task["0"], base["simulations"][0])
            self.assertEqual(by_task["2"], base["simulations"][2])
            self.assertEqual(by_task["1"], replacement["simulations"][0])
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["unaffected_trajectory_equivalence"])
            self.assertEqual(manifest["replacement_task_ids"], ["1"])


if __name__ == "__main__":
    unittest.main()
