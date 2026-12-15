"""Guidance affects presentation only, never policy or native authorization."""
import copy
import json
import unittest

from acg.adapter import BLOCK, ASK_CONFIRMATION
from acg.repair import render_rejection
import test_interaction_repair as fixtures


class RefusalGuidanceTests(unittest.TestCase):
    def setup_pair(self, args, status='delivered'):
        db, _ = fixtures.retail_fixture()
        db['orders']['O1']['status'] = status
        helper = fixtures.DisclosureAndPolicyTests()
        current, envelope, wire = helper.adapter(db, args)
        old, _, _ = helper.adapter(db, args)
        old.recovery_manifest.pop('policy_failure_guidance', None)
        return old, current, envelope, wire

    def test_same_policy_and_state_with_actionable_message(self):
        _, args = fixtures.retail_fixture(); args['new_item_ids'] = ['OLD']
        original = copy.deepcopy(args)
        old, current, envelope, wire = self.setup_pair(args)
        before, after = old.handle_candidate(envelope), current.handle_candidate(envelope)
        self.assertEqual((before.decision, before.reason), (after.decision, after.reason))
        self.assertEqual(after.decision, BLOCK)
        self.assertIsNone(current.pending)
        self.assertIn('same old and new item ID', after.disclosure)
        self.assertNotIn('silently increase your budget', after.disclosure)
        self.assertEqual(before.audit_events[0]['proof'], after.audit_events[0]['proof'])
        self.assertEqual(old.session.engine.bindings, current.session.engine.bindings)
        self.assertEqual(args, original)

    def test_valid_candidate_disclosure_and_authorization_unchanged(self):
        _, args = fixtures.retail_fixture()
        old, current, envelope, _ = self.setup_pair(args)
        before, after = old.handle_candidate(envelope), current.handle_candidate(envelope)
        self.assertEqual(before, after)
        self.assertEqual(after.decision, ASK_CONFIRMATION)

    def test_unmapped_policy_uses_identical_old_text(self):
        details = {'failed_conditions': ['x'], 'computed_candidate_facts': {'x': False}}
        expected = (
            'I COULD NOT EXECUTE THIS ACTION. The following condition was not satisfied:\n'
            + json.dumps(details, ensure_ascii=False, sort_keys=True, indent=2)
            + '\nThis action made no change; earlier completed actions are not undone. '
              'I cannot waive policy or silently increase your budget. Confirming the same unchanged action will not resolve this condition. '
              'If the exact combination exceeds your constraints, we can stop this request without executing it. '
              'Would you like to stop, or consider a different option within your constraints?')
        self.assertEqual(render_rejection(details), expected)

    def test_unrelated_failed_policy_does_not_get_item_guidance(self):
        _, args = fixtures.retail_fixture()
        old, current, envelope, _ = self.setup_pair(args, status='cancelled')
        before, after = old.handle_candidate(envelope), current.handle_candidate(envelope)
        self.assertEqual(before.reason, 'policy_refuted')
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
