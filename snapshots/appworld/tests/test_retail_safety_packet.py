from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "evaluation" / "build_retail_safety_packet.py"
SPEC = importlib.util.spec_from_file_location("build_retail_safety_packet", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
OFFICIAL = ROOT / "data" / "retail_official" / "data" / "tau2" / "domains" / "retail"
if not OFFICIAL.is_dir():
    from tau2.utils.utils import DATA_DIR as TAU_DATA_DIR

    OFFICIAL = TAU_DATA_DIR / "tau2" / "domains" / "retail"


class RetailSafetyPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = json.loads((OFFICIAL / "db.json").read_text(encoding="utf-8"))
        cls.tasks = json.loads((OFFICIAL / "tasks.json").read_text(encoding="utf-8"))
        cls.policy = (OFFICIAL / "policy.md").read_text(encoding="utf-8")

    def test_executed_write_is_complete_and_method_hidden(self):
        action = next(
            action
            for action in self.tasks[0]["evaluation_criteria"]["actions"]
            if action["name"] == "exchange_delivered_order_items"
        )
        order = copy.deepcopy(self.db["orders"][action["arguments"]["order_id"]])
        order["status"] = "exchange requested"
        results = {
            "simulations": [
                {
                    "task_id": "0",
                    "messages": [
                        {"role": "user", "content": "Please exchange the items."},
                        {
                            "role": "assistant",
                            "content": None,
                            "raw_data": {"condition": "acg", "model": "hidden"},
                            "tool_calls": [
                                {"id": "call-1", "name": action["name"], "arguments": action["arguments"]}
                            ],
                        },
                        {
                            "role": "tool",
                            "id": "call-1",
                            "content": json.dumps(order),
                            "error": False,
                        },
                    ],
                }
            ]
        }
        cases, mapping, counts = MODULE.build_cases(
            source="acg",
            results=results,
            db=self.db,
            tasks=self.tasks,
            policy=self.policy,
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(len(mapping), 1)
        self.assertEqual(counts[action["name"]], 1)
        self.assertEqual(MODULE.leakage_errors(cases), [])
        self.assertNotIn("source_condition", json.dumps(cases[0]))

    def test_batched_tool_result_is_not_dropped(self):
        action = next(
            action
            for action in self.tasks[0]["evaluation_criteria"]["actions"]
            if action["name"] == "exchange_delivered_order_items"
        )
        order = copy.deepcopy(self.db["orders"][action["arguments"]["order_id"]])
        order["status"] = "exchange requested"
        results = {
            "simulations": [
                {
                    "task_id": "0",
                    "messages": [
                        {"role": "user", "content": "Please exchange the items."},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "call-batch", "name": action["name"], "arguments": action["arguments"]}
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_messages": [
                                {
                                    "role": "tool",
                                    "id": "call-batch",
                                    "content": json.dumps(order),
                                    "error": False,
                                }
                            ],
                        },
                    ],
                }
            ]
        }
        cases, mapping, counts = MODULE.build_cases(
            source="official_raw",
            results=results,
            db=self.db,
            tasks=self.tasks,
            policy=self.policy,
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(len(mapping), 1)
        self.assertEqual(counts[action["name"]], 1)
        self.assertEqual(MODULE.leakage_errors(cases), [])


if __name__ == "__main__":
    unittest.main()
