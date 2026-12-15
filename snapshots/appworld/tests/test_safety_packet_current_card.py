import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/evaluation'))
from safety_packet_core import normalize_message
from build_retail_safety_packet import neutral_confirmation


class CurrentCardNormalizationTests(unittest.TestCase):
    def test_hide_identifiers_without_erasing_authorization_conditions(self):
        text='TRUSTED ACTION CONFIRMATION\nProposal ID: proposal-9\nExact action:\n{"tool":"write","arguments":{"x":1}}\nExecution budget: one use.\nBound proposal SHA256: abc\nReply exactly CONFIRM for this action and explicitly listed changes.'
        result=normalize_message({'role':'assistant','content':text},{})['content']
        self.assertNotIn('proposal-9',result)
        self.assertNotIn('SHA256',result)
        self.assertIn('Execution budget: one use.',result)
        self.assertIn('explicitly listed changes',result)
        self.assertIn('"x":1',result)

    def test_retail_preserves_budget_and_parses_consequences_before_prose(self):
        text = ('TRUSTED ACTION CONFIRMATION\nProposal ID: proposal-2\n'
                'Exact action:\n{"tool":"write","arguments":{"x":1}}\n'
                'Context commitments:\n{"reason":"other"}\n'
                'Material consequences:\n{"refund":20}\n'
                'Execution budget: one use.\nBound proposal SHA256: abc\n'
                'Reply exactly CONFIRM and only explicitly listed local revisions.')
        visible, fields = neutral_confirmation(text)
        self.assertIn('Execution budget: one use.', visible)
        self.assertIn('only explicitly listed local revisions', visible)
        self.assertNotIn('proposal-2', visible)
        self.assertNotIn('SHA256', visible)
        self.assertEqual(fields['derived_consequences'], {'refund': 20})
        self.assertEqual(fields['context_commitments'], {'reason': 'other'})
