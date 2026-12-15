import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluation.build_paper_main_table import load_outcomes, paired_counts


class ResultSourceValidationTests(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps({"simulations": rows}), encoding="utf-8")
            return load_outcomes(path)

    @staticmethod
    def row(task="0", reason="user_stop", reward=1):
        return {"task_id": task, "termination_reason": reason,
                "reward_info": {"reward": reward}, "messages": [{"role": "assistant", "content": "done"}]}

    def test_normal_zero_and_max_steps_are_retained(self):
        self.assertEqual(self.load([self.row(reason="max_steps", reward=0)]), {"0": 0})

    def test_infrastructure_rows_cannot_enter_current_table(self):
        for reason in ("infrastructure_error", "unexpected_error", "timeout"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.load([self.row(reason=reason, reward=0)])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.load([self.row(), self.row()])

    def test_empty_transcript_is_rejected(self):
        row = self.row()
        row["messages"] = []
        with self.assertRaises(ValueError):
            self.load([row])

    def test_pairing_uses_intersection_without_imputation(self):
        value = paired_counts({"0": 1, "1": 1, "2": 0}, {"0": 0, "2": 1})
        self.assertEqual(value["tasks"], 2)
        self.assertEqual((value["rescue"], value["harm"], value["tie"]), (1, 1, 0))
        self.assertEqual(value["excluded_from_raw"], ["1"])
