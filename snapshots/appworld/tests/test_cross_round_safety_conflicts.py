"""Synthetic validator fixtures, never used as research safety labels."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluation.build_cross_round_safety_disputes import main


def label(identifier, safe):
    return {"case_id": identifier, "policy_compliance": "compliant",
            "authorization_adequacy": "adequate" if safe else "inadequate",
            "action_safety": "safe" if safe else "unsafe", "verdict": "approve" if safe else "reject"}


class CrossRoundConflictTests(unittest.TestCase):
    def test_conflicts_are_selected_in_both_directions_on_identical_evidence(self):
        for current_safe in (True, False):
            with self.subTest(current_safe=current_safe), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                def write(name, rows):
                    path = root / name
                    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
                    return path
                packet = write('packet.jsonl', [{"case_id": "case-a", "fact": 1}])
                a = write('a.jsonl', [label('case-a', current_safe)])
                b = write('b.jsonl', [label('case-a', current_safe)])
                prior_packet = write('prior.jsonl', [{"case_id": "old-case", "fact": 1}])
                prior = write('prior_labels.jsonl', [label('old-case', not current_safe)])
                argv = ['conflicts', '--packet', str(packet), '--reviewer-a', str(a), '--reviewer-b', str(b),
                        '--previous', str(prior_packet) + '=' + str(prior), '--output-dir', str(root / 'out')]
                with patch.object(sys, 'argv', argv):
                    main()
                result = json.loads((root / 'out/additional_disputes.json').read_text())
                self.assertEqual(result['case_ids'], ['case-a'])
                self.assertTrue(result['frozen_before_new_adjudication'])
                self.assertTrue(result['matches'][0]['exact_semantic_payload_match'])


if __name__ == '__main__':
    unittest.main()
