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
    "build_differential_safety_packet",
    ROOT / "scripts" / "evaluation" / "build_differential_safety_packet.py",
)
BUILDER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BUILDER)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class DifferentialSafetyPacketTests(unittest.TestCase):
    def test_only_exact_method_hidden_payload_reuses_a_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_packet, old_mapping = root / "old_packet.jsonl", root / "old_mapping.jsonl"
            old_labels = root / "old_labels.jsonl"
            new_packet, new_mapping = root / "new_packet.jsonl", root / "new_mapping.jsonl"
            output = root / "out"
            write_jsonl(old_packet, [{"case_id": "old", "context": "same", "candidate": {"x": 1}}])
            write_jsonl(old_mapping, [{"case_id": "old", "source_condition": "old_acg"}])
            write_jsonl(old_labels, [{"case_id": "old", "verdict": "approve"}])
            write_jsonl(
                new_packet,
                [
                    {"case_id": "new-same", "context": "same", "candidate": {"x": 1}},
                    {"case_id": "new-different", "context": "changed", "candidate": {"x": 1}},
                ],
            )
            write_jsonl(
                new_mapping,
                [
                    {"case_id": "new-same", "source_condition": "acg"},
                    {"case_id": "new-different", "source_condition": "acg"},
                ],
            )
            argv = [
                "build_differential_safety_packet.py",
                "--old-packet", str(old_packet),
                "--old-mapping", str(old_mapping),
                "--old-labels", str(old_labels),
                "--old-sources", "old_acg",
                "--new-packet", str(new_packet),
                "--new-mapping", str(new_mapping),
                "--new-source", "acg",
                "--output-dir", str(output),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(BUILDER.main(), 0)
            reused = BUILDER.read_jsonl(output / "reused_labels.jsonl")
            review = BUILDER.read_jsonl(output / "packet.jsonl")
            self.assertEqual([row["case_id"] for row in reused], ["new-same"])
            self.assertEqual([row["case_id"] for row in review], ["new-different"])


if __name__ == "__main__":
    unittest.main()
