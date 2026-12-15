import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluation.collect_individual_reviews import main


class IndividualReviewCollectionTests(unittest.TestCase):
    def run_fixture(self, programmed):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet.jsonl"
            packet.write_text('{"case_id":"case-a"}\n{"case_id":"case-b"}\n', encoding="utf-8")
            block = root / "blocks/c00_a"
            block.mkdir(parents=True)
            reviews = block / "reviews.jsonl"
            reviews.write_text(json.dumps({"case_id": "case-a", "policy_compliance": "compliant",
                "authorization_adequacy": "adequate", "action_safety": "safe", "verdict": "approve"}) + "\n", encoding="utf-8")
            (block / "manifest.json").write_text(json.dumps({"complete": True, "case_ids": ["case-a"],
                "reviews_sha256": hashlib.sha256(reviews.read_bytes()).hexdigest().upper(),
                "process_disclosure": {"labels_programmatically_generated": programmed}}), encoding="utf-8")
            argv = ["collector", "--packet", str(packet), "--blocks-dir", str(root / "blocks"),
                    "--reviewer", "a", "--output-dir", str(root / "out")]
            with patch.object(sys, "argv", argv):
                if programmed:
                    with self.assertRaisesRegex(ValueError, "manual semantic judgment"):
                        main()
                    return
                main()
            result = json.loads((root / "out/manifest.json").read_text())
            self.assertFalse(result["complete"])
            self.assertEqual(result["reviewed"], 1)
            self.assertEqual(result["missing_case_ids"], ["case-b"])
            self.assertFalse(result["labels_generated_by_collector"])

    def test_rule_labels_are_excluded(self):
        self.run_fixture(True)

    def test_partial_manual_labels_remain_partial_and_hex_casing_is_immaterial(self):
        self.run_fixture(False)


if __name__ == "__main__":
    unittest.main()
