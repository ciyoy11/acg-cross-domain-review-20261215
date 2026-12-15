import copy
import unittest

import run as pilot
from migration import migrate
from acg.core import AuthorizationClosureEngine, EffectRequest


def active_engine():
    spec = pilot.reference_spec()
    spec['derivations'].append(dict(id='unrelated', output='independent', expression=pilot.ATOM('other'), authority='confirm'))
    engine = AuthorizationClosureEngine(spec)
    for key, value in pilot.state().items():
        if key != 'confirmed':
            engine.commit_atom(key, value, kind='commitment', evidence_ids=('input',), authorized=True)
    engine.derive_all()
    engine.confirm_derived('approval', 'user-approval')
    engine.confirm_derived('independent', 'other-approval')
    return engine


class MigrationTests(unittest.TestCase):
    def test_scope_change_requires_separate_migration(self):
        old = active_engine()
        spec = copy.deepcopy(old.spec)
        spec['authorization_scope'] = {'namespace':'different'}
        with self.assertRaises(ValueError):
            migrate(old, spec)

    def test_rule_change_invalidates_approval_but_preserves_unrelated(self):
        old = active_engine()
        pending = old.prepare(EffectRequest('purchase', {'resource':'R0'}))
        new_spec = copy.deepcopy(old.spec)
        # Same value, different rule semantics: old consent still must expire.
        new_spec['derivations'][0]['expression'] = pilot.OP('add', pilot.ATOM('fee'), pilot.ATOM('base'))
        new, audit = migrate(old, new_spec)
        self.assertTrue(old.bindings['approval'].authorized)
        self.assertFalse(new.bindings['approval'].authorized)
        self.assertEqual(new.bindings['independent'], old.bindings['independent'])
        self.assertIn(pending.reservation_id, audit['cancelled_reservations'])
        self.assertNotIn(pending.reservation_id, new.reservations)
        self.assertEqual(new.prepare(EffectRequest('purchase', {'resource':'R0'})).decision, 'ask')

    def test_changed_effect_cancels_prepared_action(self):
        old = active_engine()
        pending = old.prepare(EffectRequest('purchase', {'resource':'R0'}))
        spec = copy.deepcopy(old.spec)
        spec['effects']['purchase']['policies'].append(dict(id='new_prohibition', expression=pilot.CONST(False)))
        new, audit = migrate(old, spec)
        self.assertIn(pending.reservation_id, audit['cancelled_reservations'])
        self.assertEqual(new.prepare(EffectRequest('purchase', {'resource':'R0'})).decision, 'block')

    def test_unchanged_spec_keeps_reservation_and_spent_budget(self):
        old = active_engine()
        pending = old.prepare(EffectRequest('purchase', {'resource':'R0'}))
        new, audit = migrate(old, old.spec)
        self.assertFalse(audit['cancelled_reservations'])
        self.assertEqual(new.commit(pending.reservation_id).decision, 'authorize')
        again, _ = migrate(new, new.spec)
        self.assertNotEqual(again.prepare(EffectRequest('purchase', {'resource':'R0'})).decision, 'authorize')

    def test_invalid_candidate_does_not_mutate_live_state(self):
        old = active_engine()
        before = copy.deepcopy(old.__dict__)
        with self.assertRaises(ValueError):
            migrate(old, {'effects': {'purchase': {'policies':[{'id':'bad', 'expression':{'op':'arbitrary_code'}}]}}})
        self.assertEqual(old.__dict__, before)


if __name__ == '__main__': unittest.main()
