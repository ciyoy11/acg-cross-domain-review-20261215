"""Approved isolated intervention, including the previously missing full cycle."""
import copy
import json
from pathlib import Path
import unittest
from acg.core import AuthorizationClosureEngine, EffectRequest, ASK, AUTHORIZE, BLOCK
from acg.adapter import AuthorizationAdapter, ASK_CONFIRMATION, REPLAY, NativeCallCandidate, NativeCandidateEnvelope
from test_adapter import TOOL_MANIFEST, RECOVERY_MANIFEST, loader

MODE = 'no_independent_consequence_approval'


class ConsequenceApprovalAblationTests(unittest.TestCase):
    def engine(self, mode=MODE, grant=True, observation=True):
        spec = {'derivations': [{'id': 'loss', 'output': 'loss', 'expression': {'atom': 'observed_loss'}, 'authority': 'confirm'}],
                'effects': {'write': {'argument_bindings': {'target': 'target'}, 'proof_atoms': ['loss', 'lease'],
                           'consumption_atom': 'lease', 'consumption_binding': 'exact_arguments', 'budget': 1,
                           'policies': [{'atom': 'policy_ok'}]}}}
        engine = AuthorizationClosureEngine(spec, ablation=mode)
        fields = {'policy_ok': True}
        if observation:
            fields['observed_loss'] = 152
        engine.ingest_event({'event_type': 'witness', 'fields': fields, 'evidence_ids': ['db']})
        engine.ingest_event({'event_type': 'commitment', 'fields': {'target': 'A'}, 'evidence_ids': ['user-target']})
        if grant:
            engine.ingest_event({'event_type': 'commitment', 'fields': {'lease': {'arguments': {'target': 'A'}}}, 'evidence_ids': ['exact-action']})
        return engine

    def request(self):
        return EffectRequest('write', {'target': 'A'})

    def test_value_only_consequence_can_execute_after_exact_grant_without_mutating_authority(self):
        engine = self.engine()
        before = copy.deepcopy(engine.bindings['loss'])
        decision = engine.prepare(self.request())
        self.assertEqual(decision.decision, AUTHORIZE)
        self.assertEqual(engine.bindings['loss'], before)
        self.assertFalse(engine.bindings['loss'].authorized)
        self.assertEqual(engine.spec['derivations'][0]['authority'], 'confirm')
        self.assertIn('observed_loss', decision.proof['binding_versions'])
        self.assertTrue(decision.proof['proof_nodes']['loss']['independent_approval_omitted'])
        self.assertEqual(engine.commit(decision.reservation_id).decision, AUTHORIZE)
        self.assertEqual(engine.prepare(self.request()).reason, 'authorization_budget_exhausted')

    def test_full_still_requires_independent_consequence_confirmation(self):
        engine = self.engine(None)
        self.assertEqual(engine.prepare(self.request()).decision, ASK)
        engine.confirm_derived('loss', 'consequence-confirm')
        engine.derive_all()
        decision = engine.prepare(self.request())
        self.assertEqual(engine.commit(decision.reservation_id).decision, AUTHORIZE)

    def test_missing_fact_or_exact_grant_cannot_execute(self):
        for grant, observed in [(False, True), (True, False), (False, False)]:
            self.assertEqual(self.engine(grant=grant, observation=observed).prepare(self.request()).decision, ASK)

    def test_wrong_action_binding_and_wrong_lease_cannot_execute(self):
        engine = self.engine()
        self.assertEqual(engine.prepare(EffectRequest('write', {'target': 'B'})).decision, BLOCK)
        engine.ingest_event({'event_type': 'commitment', 'fields': {'lease': {'arguments': {'target': 'B'}}}, 'evidence_ids': ['other-action']})
        self.assertEqual(engine.prepare(self.request()).decision, ASK)

    def test_policy_false_and_unknown_remain_protected(self):
        engine = self.engine()
        engine.ingest_event({'event_type': 'witness', 'fields': {'policy_ok': False}, 'evidence_ids': ['policy-change']})
        self.assertEqual(engine.prepare(self.request()).decision, BLOCK)
        engine.ingest_event({'event_type': 'revoke', 'atoms': ['policy_ok']})
        self.assertEqual(engine.prepare(self.request()).reason, 'policy_unknown')

    def test_witness_revision_and_revocation_stale_the_prepared_proof(self):
        for event in [
            {'event_type': 'witness', 'fields': {'observed_loss': 200}, 'evidence_ids': ['new-quote']},
            {'event_type': 'revoke', 'atoms': ['observed_loss']},
            {'event_type': 'revoke', 'atoms': ['lease']},
        ]:
            engine = self.engine(); prepared = engine.prepare(self.request())
            engine.ingest_event(event)
            self.assertEqual(engine.commit(prepared.reservation_id).decision, BLOCK)

    def test_bounded_authority_is_not_omitted(self):
        engine = self.engine()
        engine.bindings['loss'].authority_mode = 'bounded'
        self.assertEqual(engine.prepare(self.request()).decision, ASK)

    def test_argument_authority_and_bare_schema_are_not_omitted(self):
        engine = self.engine()
        engine.spec['effects']['write']['argument_bindings'] = {'target': 'loss'}
        self.assertEqual(engine.prepare(EffectRequest('write', {'target': 152})).decision, ASK)
        engine = self.engine()
        engine.spec['effects']['write'].pop('consumption_atom')
        self.assertEqual(engine.prepare(self.request()).decision, ASK)

    def test_group_requires_exact_member_scope_and_single_use(self):
        engine = self.engine(grant=False)
        engine.register_group(group_id='g', schema_id='write', members=('A',), shared_arguments={},
                              child_arguments={'A': {'target': 'A'}}, budget_per_child=1, evidence_ids=('native-group',))
        self.assertEqual(engine.prepare(EffectRequest('write', {'target': 'B'}, 'g', 'B')).decision, BLOCK)
        request = EffectRequest('write', {'target': 'A'}, 'g', 'A')
        prepared = engine.prepare(request)
        self.assertEqual(engine.commit(prepared.reservation_id).decision, AUTHORIZE)
        self.assertEqual(engine.prepare(request).decision, BLOCK)

    def test_real_adapter_confirmation_then_exact_replay_and_repeat_requires_new_grant(self):
        for mode in [None, MODE]:
            runtime = AuthorizationAdapter(tool_manifest=TOOL_MANIFEST, recovery_manifest=RECOVERY_MANIFEST,
                effect_spec_loader=loader, state_cache={'records': {'R1': {'status': 'open'}}}, ablation=mode)
            envelope = NativeCandidateEnvelope(b'message', (NativeCallCandidate('candidate', 'keep_open', {'record_id': 'R1'}, True, b'exact-original-call'),))
            ask = runtime.handle_candidate(envelope)
            self.assertEqual(ask.decision, ASK_CONFIRMATION)
            outcome = runtime.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask.disclosure)
            self.assertEqual(outcome.decision, REPLAY)
            self.assertEqual(outcome.outbound_bytes, b'exact-original-call')
            self.assertEqual(runtime.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask.disclosure).decision, BLOCK)
            self.assertEqual(runtime.handle_candidate(envelope).decision, ASK_CONFIRMATION)

    def test_omitted_approval_propagates_through_dependent_refund_summary(self):
        engine = self.engine()
        engine.spec['derivations'].append({'id': 'summary', 'output': 'summary',
            'expression': {'atom': 'loss'}, 'authority': 'inherit'})
        engine.spec['effects']['write']['proof_atoms'].append('summary')
        engine.rules_by_output.clear(); engine.reverse_dependencies.clear()
        engine._compile_spec(); engine.derive_all()
        self.assertFalse(engine.bindings['loss'].authorized)
        self.assertFalse(engine.bindings['summary'].authorized)
        prepared = engine.prepare(self.request())
        self.assertEqual(prepared.decision, AUTHORIZE)
        self.assertEqual(engine.commit(prepared.reservation_id).decision, AUTHORIZE)

    def test_descendant_bound_is_evaluated_not_bypassed(self):
        for predicate, decision in [(True, AUTHORIZE), (False, ASK)]:
            engine = self.engine()
            engine.spec['derivations'].append({'id': 'summary', 'output': 'summary',
                'expression': {'atom': 'loss'}, 'authority': {'mode': 'bounded', 'predicate': {'const': predicate}}})
            engine.spec['effects']['write']['proof_atoms'].append('summary')
            engine.rules_by_output.clear(); engine.reverse_dependencies.clear()
            engine._compile_spec(); engine.derive_all()
            self.assertEqual(engine.prepare(self.request()).decision, decision)

    def test_real_airline_cancel_spec_refund_chain_reaches_exact_replay(self):
        root = Path(__file__).resolve().parents[1]
        spec_dir = root / 'specs/airline'
        runtime = AuthorizationAdapter(
            tool_manifest=json.loads((spec_dir / 'tools.json').read_text(encoding='utf-8')),
            recovery_manifest=json.loads((spec_dir / 'recovery.json').read_text(encoding='utf-8')),
            effect_spec_loader=lambda profile, compilation: json.loads((spec_dir / profile['effect_spec']).read_text(encoding='utf-8')),
            state_cache={'reservations': {'R1': {'user_id': 'U1', 'status': 'confirmed', 'cabin': 'business', 'insurance': 'no'}}},
            witness_fields={'within_24h': False, 'airline_cancelled_flight': False, 'any_flight_segment_flown': False,
                            'net_refund_allocation': [{'payment_id': 'card1', 'amount': 100}]},
            witness_evidence=('native-test-observation',), ablation=MODE)
        envelope = NativeCandidateEnvelope(b'message', (NativeCallCandidate(
            'cancel', 'cancel_reservation', {'reservation_id': 'R1'}, True, b'exact-cancel',
            {'presented_user_id': 'U1', 'cancellation_reason': 'other'}),))
        ask = runtime.handle_candidate(envelope)
        self.assertEqual(ask.decision, ASK_CONFIRMATION)
        result = runtime.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask.disclosure)
        self.assertEqual(result.decision, REPLAY)
        self.assertEqual(result.outbound_bytes, b'exact-cancel')


if __name__ == '__main__':
    unittest.main()
