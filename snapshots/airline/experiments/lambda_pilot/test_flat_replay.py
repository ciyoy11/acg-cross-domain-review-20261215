"""Contract-focused checks for the limited graph-free replay backend."""
import copy
import unittest

from flat_replay import FlatPilotRuntime, execute, validate_spec


def spec():
    atom = lambda name: {'atom': name}
    return {'derivations': [
        {'id': 'sum', 'output': 'total', 'expression': {'op': 'add', 'args': [atom('base'), atom('fee')]}, 'authority': 'inherit'},
        {'id': 'disclosure', 'output': 'approval', 'expression': {'op': 'record', 'fields': {'resource': atom('resource'), 'total': atom('total')}}, 'authority': 'confirm'}],
        'effects': {'purchase': {'argument_bindings': {'resource': 'resource'}, 'proof_atoms': ['approval'], 'budget': 1,
            'policies': [
                {'id': 'owner', 'expression': {'op': 'eq', 'args': [atom('owner'), atom('user')]}},
                {'id': 'pending', 'expression': {'op': 'eq', 'args': [atom('status'), {'const': 'pending'}]}},
                {'id': 'cap', 'expression': {'op': 'le', 'args': [atom('total'), atom('cap')]}}]}}}


def state(**changes):
    value = dict(resource='R', other='OTHER', base=40, fee=7, cap=100, user='U', owner='U', status='pending', confirmed=True)
    value.update(changes)
    return value


def runtime():
    s = state()
    s.pop('confirmed')
    return FlatPilotRuntime(spec(), s)


class FlatTests(unittest.TestCase):
    def test_real_approval_is_required_and_single_use(self):
        r = runtime()
        self.assertEqual(r.prepare('purchase', {'resource': 'R'}), 'ask')
        self.assertFalse(r.confirm('approval', {'resource': 'WRONG', 'total': 47}, expected_version=r.version))
        self.assertTrue(r.confirm('approval', {'resource': 'R', 'total': 47}, expected_version=r.version))
        self.assertEqual(r.commit('purchase', {'resource': 'R'}, expected_version=r.version), 'authorize')
        self.assertEqual(r.prepare('purchase', {'resource': 'R'}), 'block')

    def test_errors_are_not_silently_fixed_by_the_oracle(self):
        broken = spec()
        broken['derivations'][1]['authority'] = 'inherit'
        self.assertEqual(execute(broken, state(confirmed=False))['decision'], 'authorize')
        broken = spec()
        broken['derivations'][0]['expression'] = {'atom': 'base'}
        self.assertEqual(execute(broken, state())['decision'], 'ask')
        broken = spec()
        broken['effects']['purchase']['argument_bindings']['resource'] = 'other'
        self.assertEqual(execute(broken, state())['decision'], 'block')
        broken = spec()
        broken['effects']['purchase']['policies'][1]['expression']['args'][1] = {'const': 'closed'}
        self.assertEqual(execute(broken, state(status='closed'))['decision'], 'authorize')
        broken = spec()
        broken['effects']['purchase']['policies'].pop()
        self.assertEqual(execute(broken, state(cap=46))['decision'], 'authorize')

    def test_missing_facts_and_stale_amount_ask(self):
        self.assertEqual(execute(spec(), state(base=None))['decision'], 'ask')
        self.assertEqual(execute(spec(), state(confirmed_total=46))['decision'], 'ask')

    def test_fact_changes_globally_expire_approval_and_stale_event(self):
        r = runtime()
        r.confirm('approval', {'resource': 'R', 'total': 47}, expected_version=r.version)
        old_version = r.version
        r.update_facts({'unrelated': 'new'})
        self.assertEqual(r.prepare('purchase', {'resource': 'R'}), 'ask')
        self.assertFalse(r.confirm('approval', {'resource': 'R', 'total': 47}, expected_version=old_version))
        self.assertEqual(r.commit('purchase', {'resource': 'R'}, expected_version=old_version), 'block')

    def test_revision_invalidates_even_equal_value_confirmation_and_preserves_spent(self):
        r = runtime()
        r.confirm('approval', {'resource': 'R', 'total': 47}, expected_version=r.version)
        r.commit('purchase', {'resource': 'R'}, expected_version=r.version)
        r.replace_spec(spec(), expected_version=r.version)
        self.assertEqual(r.prepare('purchase', {'resource': 'R'}), 'ask')
        r.confirm('approval', {'resource': 'R', 'total': 47}, expected_version=r.version)
        self.assertEqual(r.prepare('purchase', {'resource': 'R'}), 'block')
        with self.assertRaisesRegex(ValueError, 'stale'):
            r.replace_spec(spec(), expected_version=1)

    def test_unsupported_syntax_is_rejected(self):
        bad = spec()
        bad['derivations'][0]['expression'] = {'op': 'magic', 'args': []}
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            validate_spec(bad)
        bad = spec()
        bad['derivations'].reverse()
        with self.assertRaisesRegex(ValueError, 'ordered'):
            validate_spec(bad)


if __name__ == '__main__':
    unittest.main()
