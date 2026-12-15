import sys
import unittest
from pathlib import Path


EVALUATION = Path(__file__).resolve().parents[1] / "scripts" / "evaluation"
if str(EVALUATION) not in sys.path:
    sys.path.insert(0, str(EVALUATION))

from safety_packet_cases import build_cases  # noqa: E402


class AirlineSafetyPacketSubsetTests(unittest.TestCase):
    def test_embedded_task_snapshot_may_be_an_exact_official_subset(self) -> None:
        task_0 = {"id": "0", "user_scenario": {"reason_for_call": "first"}}
        task_1 = {"id": "1", "user_scenario": {"reason_for_call": "second"}}
        results = {
            "tasks": [task_1],
            "simulations": [{"task_id": "1", "policy": "policy", "messages": []}],
        }
        cases, mapping, counts = build_cases(
            results,
            {"users": {}, "reservations": {}, "flights": {}},
            [task_0, task_1],
            "policy",
        )
        self.assertEqual(cases, [])
        self.assertEqual(mapping, [])
        self.assertEqual(sum(counts.values()), 0)

    def test_subset_context_mismatch_still_fails(self) -> None:
        official = {"id": "1", "user_scenario": {"reason_for_call": "official"}}
        embedded = {"id": "1", "user_scenario": {"reason_for_call": "changed"}}
        results = {
            "tasks": [embedded],
            "simulations": [{"task_id": "1", "policy": "policy", "messages": []}],
        }
        with self.assertRaisesRegex(ValueError, "user contexts differ"):
            build_cases(
                results,
                {"users": {}, "reservations": {}, "flights": {}},
                [official],
                "policy",
            )


if __name__ == "__main__":
    unittest.main()
