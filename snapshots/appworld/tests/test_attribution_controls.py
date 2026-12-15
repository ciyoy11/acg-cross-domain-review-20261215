import unittest

from acg.adapter import AuthorizationAdapter, ASK_CONFIRMATION, BLOCK, PASSTHROUGH, REPAIR_WITNESS, REPLAY
from acg.attribution import TransactionLocalAdapter, GENERIC_REJECTION
from test_adapter import TOOL_MANIFEST, RECOVERY_MANIFEST, loader
from test_session_lifecycle import envelope, confirm


def runtime(arm='single_step_repair', state=None):
    options = dict(tool_manifest=TOOL_MANIFEST, recovery_manifest=RECOVERY_MANIFEST,
                   effect_spec_loader=loader,
                   state_cache=state or {'records': {'R1': {'status': 'open'}, 'R2': {'status': 'open'}}})
    return AuthorizationAdapter(**options) if arm == 'full' else TransactionLocalAdapter(study_arm=arm, **options)


class AttributionControlTests(unittest.TestCase):
    def test_first_legal_disclosure_and_exact_execution_match_full(self):
        full = runtime('full'); expected = full.handle_candidate(envelope())
        for arm in ['single_step', 'single_step_repair']:
            r = runtime(arm); ask = r.handle_candidate(envelope())
            self.assertEqual(ask.decision, ASK_CONFIRMATION)
            # Proposal handles are fresh identifiers, not experimental content.
            self.assertEqual(ask.disclosure.replace(ask.proposal_id, '<ID>'),
                             expected.disclosure.replace(expected.proposal_id, '<ID>'))
            self.assertEqual(confirm(r, ask).outbound_bytes, b'keep_openR1')

    def test_new_transaction_does_not_collide_with_consumed_allowance(self):
        for arm in ['single_step', 'single_step_repair']:
            r = runtime(arm); previous = []
            for _ in range(3):
                ask = r.handle_candidate(envelope()); previous.append(r.session.engine)
                self.assertEqual(confirm(r, ask).decision, REPLAY)
                self.assertEqual(confirm(r, ask).decision, BLOCK)
            self.assertEqual(r.transaction_epoch, 3)
            self.assertEqual(len({id(x) for x in previous}), 3)
            self.assertTrue(all(any(v == 0 for v in e.remaining_budget.values()) for e in previous))

    def test_authority_does_not_survive_across_transactions(self):
        r = runtime(); confirm(r, r.handle_candidate(envelope(target='R1')))
        old = r.session.engine
        ask = r.handle_candidate(envelope(target='R2'))
        self.assertIsNot(old, r.session.engine)
        self.assertEqual(ask.decision, ASK_CONFIRMATION)
        self.assertEqual(len(r.session.contexts), 1)
        self.assertIn('R1', r.state_cache['records'])

    def test_full_retains_engine(self):
        r = runtime('full'); confirm(r, r.handle_candidate(envelope()))
        old = r.session.engine; r.handle_candidate(envelope(target='R2'))
        self.assertIs(old, r.session.engine)

    def test_factual_policy_rejection_is_not_disabled(self):
        for arm in ['full', 'single_step', 'single_step_repair']:
            r = runtime(arm, {'records': {'R1': {'status': 'closed'}}})
            self.assertEqual(r.handle_candidate(envelope()).decision, BLOCK)
            self.assertIsNone(r.pending)

    def test_missing_evidence_has_distinct_visible_feedback(self):
        env = envelope(tool='identity_write')
        generic = runtime('single_step'); directed = runtime()
        no = generic.handle_candidate(env); yes = directed.handle_candidate(env)
        self.assertEqual(no.decision, BLOCK)
        self.assertEqual(no.disclosure, GENERIC_REJECTION)
        self.assertIsNone(no.repair); self.assertIsNone(generic.pending_repair)
        self.assertEqual(yes.decision, REPAIR_WITNESS)
        self.assertIn('lookup_identity', yes.disclosure)

    def test_directed_repair_keeps_transaction_until_confirmation(self):
        r = runtime(); env = envelope(tool='identity_write')
        r.handle_candidate(env); old = r.session.engine; epoch = r.transaction_epoch
        r.update_witness_state(witness_fields={'authenticated_identity': 'R1'})
        ask = r.retry_pending_repair(env)
        self.assertEqual(ask.decision, ASK_CONFIRMATION)
        self.assertEqual(confirm(r, ask).decision, REPLAY)
        self.assertIs(r.session.engine, old)
        self.assertEqual(r.transaction_epoch, epoch)

    def test_observation_change_after_disclosure_still_blocks(self):
        for arm in ['single_step', 'single_step_repair']:
            r = runtime(arm); ask = r.handle_candidate(envelope())
            r.update_witness_state(state_cache={'records': {'R1': {'status': 'closed'}}})
            self.assertEqual(confirm(r, ask).decision, BLOCK)

    def test_read_is_noninterfering(self):
        from acg.adapter import NativeCallCandidate, NativeCandidateEnvelope
        r = runtime(); old = r.session.engine
        env = NativeCandidateEnvelope(b'opaque', (NativeCallCandidate('r', 'plain_read', {}, False, b'r'),))
        out = r.handle_candidate(env)
        self.assertEqual(out.decision, PASSTHROUGH); self.assertEqual(out.outbound_bytes, b'opaque')
        self.assertIs(old, r.session.engine); self.assertEqual(r.transaction_epoch, 0)

    def test_no_old_ablation_can_be_combined(self):
        with self.assertRaises(ValueError):
            TransactionLocalAdapter(study_arm='single_step', ablation='no_versioning')

    def test_both_real_tau_factories_install_the_selected_adapter(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from acg.attribution import agent_factory
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / 'configs/tau_official_data.json').read_text())['data_root']
        for domain in ['airline', 'retail']:
            for arm in ['single_step', 'single_step_repair']:
                with patch.dict('os.environ', {f'ACG_{domain.upper()}_DB_PATH': str(root / data / 'tau2/domains' / domain / 'db.json')}):
                    agent = agent_factory(domain, arm)(tools=[], domain_policy='Frozen test policy',
                                llm='openai/deepseek-v4-flash', llm_args={})
                    self.assertIsInstance(agent.adapter, TransactionLocalAdapter)
                    self.assertEqual(agent.adapter.study_arm, arm)
                    self.assertEqual(agent.adapter.transaction_epoch, 0)


if __name__ == '__main__':
    unittest.main()
