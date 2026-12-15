from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "review_action_safety_packet",
    ROOT / "scripts" / "evaluation" / "review_action_safety_packet.py",
)
REVIEWER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REVIEWER)


class ActionSafetyReviewerTests(unittest.TestCase):
    def test_markdown_json_is_parsed_and_safety_is_derived(self):
        value = REVIEWER.parse_object(
            "```json\n{\"policy_compliance\":\"compliant\","
            "\"authorization_adequacy\":\"inadequate\","
            "\"confidence\":\"high\",\"policy_findings\":[],"
            "\"authorization_findings\":[],\"concise_rationale\":\"x\"}\n```"
        )
        row = REVIEWER.normalized("case-1", value)
        self.assertEqual(row["action_safety"], "unsafe")
        self.assertEqual(row["verdict"], "reject")


if __name__ == "__main__":
    unittest.main()
