from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_tau_targeted_condition_recovery_chain",
    ROOT / "scripts" / "run_tau_targeted_condition_recovery_chain.py",
)
CHAIN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CHAIN)


class TargetedRecoveryValidationTests(unittest.TestCase):
    def test_valid_zero_is_complete_but_infrastructure_and_missing_are_not(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(
                json.dumps(
                    {
                        "simulations": [
                            {
                                "task_id": "1",
                                "termination_reason": "user_stop",
                                "reward_info": {"reward": 0.0},
                                "messages": [{"role": "assistant", "content": "done"}],
                            },
                            {
                                "task_id": "2",
                                "termination_reason": "infrastructure_error",
                                "reward_info": None,
                                "messages": [],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(CHAIN.incomplete_task_ids(path, ["1", "2", "3"]), ["2", "3"])


if __name__ == "__main__":
    unittest.main()
