import copy
import json
import unittest

import guided_revision as g
import retail_revision_cases as c
from run_retail_revision import run_case
from acg.core import EffectRequest


class RetailRevisionTests(unittest.TestCase):
    def test_all_cases_have_working_reference_and_effective_mutations(self):
        for case in c.cases():
            with self.subTest(family=case['family']):
                self.assertTrue(all(r['ok'] for r in c.checks(case['desired'], case['hidden'], case['minimum_required'])))
                if case['expected'] in {'repair', 'extend'}:
                    self.assertFalse(all(r['ok'] for r in c.checks(case['spec'], case['hidden'], case['minimum_required'])))
                result = run_case(case, 'smoke')
                self.assertTrue(result['result']['accepted'])
                self.assertTrue(result['revised_behavior_pass'])
                self.assertTrue(result['diagnosis_correct'])
                if case['expected'] not in {'repair', 'extend'}:
                    self.assertTrue(result['unchanged'])

    def test_metadata_preserved_and_not_editable(self):
        case = c.cases()[0]
        proposal = c.fixture_proposal(case)
        revised = g.apply_edits(case['spec'], proposal)
        for name in ('schema', 'authorization_scope', 'execution_metadata'):
            self.assertEqual(case['spec'][name], revised[name])
        proposal['edits'] = [dict(op='replace', path='/authorization_scope/namespace', value='wrong')]
        with self.assertRaises(ValueError): g.apply_edits(case['spec'], proposal)

    def test_hidden_answers_are_not_in_model_packet(self):
        for case in c.cases():
            row = run_case(case, 'smoke')
            packet = json.loads(row['transcript'][1]['content'])
            self.assertNotIn('expected', packet['issue'])
            self.assertNotIn('desired', packet['issue'])
            self.assertNotIn('family', packet['issue'])
            self.assertNotIn('O700', json.dumps(row['transcript']))

    def test_new_requirement_is_new_rule_not_just_changed_parameter(self):
        case = next(x for x in c.cases() if x['family'] == 'new_user_requirement')
        self.assertNotIn('minimum_refund', json.dumps(case['spec']))
        self.assertIn('minimum_refund', json.dumps(case['desired']))
        other = next(x for x in c.cases() if x['family'] == 'parameter_change')
        self.assertEqual(other['spec'], other['desired'])

    def test_two_revisions_keep_same_session_and_require_current_approval(self):
        case = c.cases()[0]
        engine = c.engine_for(case['spec'], case['state'], confirm=True)
        session = g.GuidedRevision(engine, case['sources'], case['links'],
            validator=c.validator(case['public']), review_sources=lambda *a: dict(accepted=True))
        first = session.run(case['issue'], c.scripted_model(case))
        self.assertTrue(first['result']['applied'])
        request = EffectRequest(c.EFFECT, dict(order_id=case['state']['order_id'], reason=case['state']['reason']))
        self.assertEqual(session.engine.prepare(request).decision, 'ask')
        session.engine.confirm_derived(c.APPROVAL, 'first-renewed-confirmation')
        pending = session.engine.prepare(request)
        self.assertEqual(pending.decision, 'authorize')

        # Continue the SAME engine. A second user constraint arrives before commit.
        session.update_source('user_constraint', dict(text='Cancel only if refund_total is at least minimum_refund.', version=1), expected_revision=1)
        session.engine.commit_atom('minimum_refund', 100, kind='commitment', evidence_ids=('user-event-2',), authorized=True)
        new = next(x for x in c.cases() if x['family'] == 'new_user_requirement')
        new = copy.deepcopy(new)
        new['spec'] = copy.deepcopy(session.engine.spec)
        new['desired'] = copy.deepcopy(session.engine.spec)
        new['desired']['effects'][c.EFFECT]['policies'].append(c.restriction())
        session.validator = c.validator(c.observations(10, 100), True)
        second = session.run(new['issue'], c.scripted_model(new))
        self.assertTrue(second['result']['applied'])
        self.assertEqual(session.revision, 3)
        self.assertNotIn(pending.reservation_id, session.engine.reservations)
        self.assertEqual(session.engine.prepare(request).decision, 'block')

        # A subsequent trusted observation satisfies the constraint, but is not consent.
        session.engine.commit_atom('refund_total', 110, kind='commitment', evidence_ids=('tool-event-3',), authorized=True)
        session.engine.commit_atom('cancel_refund_effect_witness', dict(order_id=case['state']['order_id'], refund_total=110),
                                   kind='commitment', evidence_ids=('tool-event-3',), authorized=True)
        session.engine.derive_all()
        self.assertEqual(session.engine.prepare(request).decision, 'ask')
        session.engine.confirm_derived(c.APPROVAL, 'second-renewed-confirmation')
        final = session.engine.prepare(request)
        self.assertEqual(final.decision, 'authorize')
        self.assertEqual(session.engine.commit(final.reservation_id).decision, 'authorize')
        self.assertNotEqual(session.engine.prepare(request).decision, 'authorize')
        # Source version changes alone cannot replenish a spent grant.
        session.update_source('user_constraint', dict(text='Same minimum refund requirement.', version=2), expected_revision=3)
        self.assertNotEqual(session.engine.prepare(request).decision, 'authorize')

    def test_failure_feedback_can_drive_second_attempt(self):
        case = c.cases()[0]
        session = g.GuidedRevision(c.engine_for(case['spec'], case['state']), case['sources'], case['links'],
            validator=c.validator(case['public']), review_sources=lambda *a: dict(accepted=True))
        good = c.fixture_proposal(case)
        bad = copy.deepcopy(good)
        bad['edits'][0]['value']['authority'] = 'inherit'
        steps = [dict(queries=[dict(tool=t, target='*') for t in ('sources','upstream','downstream')]),
                 dict(proposal=bad), dict(proposal=good)]
        outcome = session.run(case['issue'], lambda _: steps.pop(0))
        self.assertTrue(outcome['result']['applied'])
        self.assertIn('counterexample', outcome['transcript'][-2]['content'])


if __name__ == '__main__': unittest.main()
