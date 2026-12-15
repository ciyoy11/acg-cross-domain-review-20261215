import copy
import unittest

import run as pilot
from maintenance import MaintenanceSession
from test_migration import active_engine
from acg.core import AuthorizationClosureEngine, EffectRequest


class MaintenanceTests(unittest.TestCase):
    def test_uncovered_tool_can_explain_extension_without_execution(self):
        engine=AuthorizationClosureEngine({'effects':{},'derivations':[]})
        session=MaintenanceSession(engine,lambda *_:dict(accepted=False))
        result=session.submit(dict(diagnosis='explain',explanation='delivery tool not supplied',
                                   next_step='Request tool documentation and an authorized policy before proposing coverage'),
                              'maintainer',expected_revision=0)
        self.assertTrue(result['requires_user_decision'])
        self.assertEqual(session.prepare(EffectRequest('delivery',{})).reason,'tool_not_covered_propose_extension')

    def test_explaining_alternative_does_not_authorize_execution(self):
        session=MaintenanceSession(active_engine(),lambda *_:dict(accepted=True))
        result=session.submit(dict(diagnosis='explain',explanation='instant delivery unsupported',
                                   next_step='Purchase without a delivery guarantee only if accepted by user'),
                              'maintainer',expected_revision=0,affected_effects=['purchase'])
        self.assertIn('R0',result['alternative']['disclosure'])
        self.assertEqual(session.prepare(EffectRequest('purchase',{'resource':'R0'})).reason,'alternative_acceptance_required')
        ticket=result['alternative']
        with self.assertRaises(ValueError):
            session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='model says user agreed',latest_visible_disclosure=ticket['disclosure'])
        session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='CONFIRM',latest_visible_disclosure=ticket['disclosure'])
        self.assertEqual(session.prepare(EffectRequest('purchase',{'resource':'R0'})).decision,'authorize')
        with self.assertRaises(ValueError):
            session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='CONFIRM',latest_visible_disclosure=ticket['disclosure'])

    def test_changed_conditions_reject_old_alternative_confirmation(self):
        session=MaintenanceSession(active_engine(),lambda *_:dict(accepted=True))
        ticket=session.propose_alternative(['purchase'],'Purchase under stated conditions')
        session.engine.commit_atom('fee',99,kind='commitment',evidence_ids=('updated-price',),authorized=True)
        with self.assertRaises(ValueError):
            session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='CONFIRM',latest_visible_disclosure=ticket['disclosure'])
        self.assertIn('purchase',session.pending_decisions)

    def test_alternative_confirmation_does_not_override_hard_policy(self):
        engine=active_engine()
        engine.commit_atom('status','closed',kind='commitment',evidence_ids=('closed',),authorized=True)
        session=MaintenanceSession(engine,lambda *_:dict(accepted=True))
        ticket=session.propose_alternative(['purchase'],'Try purchase')
        session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='CONFIRM',latest_visible_disclosure=ticket['disclosure'])
        self.assertEqual(session.prepare(EffectRequest('purchase',{'resource':'R0'})).decision,'block')

    def test_unrelated_observation_does_not_cancel_alternative(self):
        session=MaintenanceSession(active_engine(),lambda *_:dict(accepted=True))
        ticket=session.propose_alternative(['purchase'],'Purchase without delivery guarantee')
        session.engine.commit_atom('unrelated_fact',17,kind='commitment',evidence_ids=('other',),authorized=True)
        session.respond_to_alternative(proposal_id=ticket['proposal_id'],user_text='CONFIRM',latest_visible_disclosure=ticket['disclosure'])
        self.assertNotIn('purchase',session.pending_decisions)

    def test_review_of_one_effect_keeps_unrelated_effect_executable(self):
        original=active_engine()
        spec=copy.deepcopy(original.spec)
        spec['effects']['other_action']=dict(argument_bindings={'resource':'other'},proof_atoms=['other'],budget=1,policies=[])
        engine=AuthorizationClosureEngine(spec)
        engine.bindings=copy.deepcopy(original.bindings)
        engine.atom_versions=copy.deepcopy(original.atom_versions)
        session=MaintenanceSession(engine,lambda *_:dict(accepted=False))
        session.mark_issue(['purchase'],'purchase policy changed')
        decision=session.prepare(EffectRequest('other_action',{'resource':'OTHER0'}))
        self.assertEqual(decision.decision,'authorize')
        self.assertEqual(session.commit(decision.reservation_id).decision,'authorize')
        self.assertEqual(session.prepare(EffectRequest('purchase',{'resource':'R0'})).decision,'block')

    def test_known_bad_spec_cannot_authorize_after_failed_repair(self):
        session=MaintenanceSession(active_engine(),lambda *_:dict(accepted=False))
        request=EffectRequest('purchase',{'resource':'R0'})
        pending=session.prepare(request)
        self.assertEqual(pending.decision,'authorize')
        session.mark_issue(['purchase'],'trusted new requirement not yet covered')
        self.assertEqual(session.commit(pending.reservation_id).decision,'block')
        self.assertEqual(session.prepare(request).reason,'specification_review_required')
        session.submit(self.proposal(session.engine),'generic',expected_revision=1)
        self.assertEqual(session.prepare(request).decision,'block')

    def test_only_trusted_validator_resolves_pending_review(self):
        session=MaintenanceSession(active_engine(),lambda *_:dict(accepted=True,resolved_effects=['purchase']))
        session.mark_issue(['purchase'],'review required')
        session.submit(self.proposal(session.engine),'generic',expected_revision=1)
        self.assertNotIn('purchase',session.pending_review)
        # Rule revision still requires renewed confirmation, independent of review.
        self.assertEqual(session.prepare(EffectRequest('purchase',{'resource':'R0'})).decision,'ask')

    def proposal(self, engine):
        spec=copy.deepcopy(engine.spec)
        spec['derivations'][0]['expression']=pilot.OP('add',pilot.ATOM('fee'),pilot.ATOM('base'))
        return dict(diagnosis='repair', explanation='same policy, revised derivation',
                    next_step='reconfirm affected consequence', evidence=[pilot.POLICY], spec=spec)

    def test_accepted_update_migrates_state_and_rejects_stale_proposal(self):
        original=active_engine()
        session=MaintenanceSession(original, lambda candidate, proposal:dict(accepted=True))
        result=session.submit(self.proposal(original),'generic',expected_revision=0)
        self.assertTrue(result['applied'])
        self.assertFalse(session.engine.bindings['approval'].authorized)
        self.assertTrue(original.bindings['approval'].authorized)
        with self.assertRaises(ValueError):
            session.submit(self.proposal(original),'generic',expected_revision=0)

    def test_validator_rejection_or_mutation_does_not_change_live_state(self):
        def reject(candidate, proposal):
            candidate.clear()
            return dict(accepted=False, reason='policy evidence insufficient')
        session=MaintenanceSession(active_engine(),reject)
        before=copy.deepcopy(session.engine.__dict__)
        result=session.submit(self.proposal(session.engine),'generic',expected_revision=0)
        self.assertFalse(result['applied'])
        self.assertEqual(session.engine.__dict__,before)
        self.assertEqual(session.revision,0)

    def test_missing_consent_asks_without_updating_spec(self):
        session=MaintenanceSession(active_engine(),lambda *_:self.fail('non-revision must not invoke spec validator'))
        result=session.submit(dict(diagnosis='ask',explanation='consent missing',next_step='request user confirmation'),
                              'maintainer',expected_revision=0)
        self.assertFalse(result['applied'])
        self.assertEqual(session.revision,0)


if __name__=='__main__': unittest.main()
