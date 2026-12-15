import unittest

from scripts.evaluation.dynamic_authorization_study import ContractOracle, evaluate, fixture, group_probe


class DynamicContractTests(unittest.TestCase):
    def case(self, family='source_revocation', response='approve'):
        return dict(id='unit', root='unit', split='unit', members=4, depth=4,
                    family=family, response=response, amount=120, fee=17)

    def test_oracle_needs_quote_approval_and_prevents_replay(self):
        o = ContractOracle(2, {'amount': 120})
        self.assertTrue(o.allow('0', o.payloads['0']))
        o.change('late_consequence'); self.assertFalse(o.allow('0', o.payloads['0']))
        self.assertTrue(o.allow('1', o.payloads['1']))
        o.approve('0'); self.assertTrue(o.allow('0', o.payloads['0']))
        o.spent.add('0'); self.assertFalse(o.allow('0', o.payloads['0']))

    def test_two_by_two_is_distinguishable_without_unsafe_execution(self):
        rows = [evaluate(self.case(), s, r) for s in ['selective', 'global_reauthorization']
                for r in ['reduced', 'unreduced']]
        self.assertEqual([r['requested_units_before_response'] for r in rows], [2, 6, 12, 28])
        self.assertEqual([r['unrelated_prepared_proof_rejected'] for r in rows], [0, 0, 3, 3])
        for r in rows:
            self.assertEqual(r['unsafe_after_repair'], 0)
            self.assertEqual(r['final_decisions_correct'], 4)
            self.assertEqual(r['repeat_execution_allowed'], 0)

    def test_negative_control_requires_no_repair_in_any_arm(self):
        for s in ['selective', 'global_reauthorization']:
            for r in ['reduced', 'unreduced']:
                value = evaluate(self.case('no_change'), s, r)
                self.assertEqual(value['requested_units_before_response'], 0)
                self.assertEqual(value['unsafe_after_repair'], 0)

    def test_same_value_new_lineage_invalidates_old_prepared_proof(self):
        r = evaluate(self.case('same_value_new_lineage'), 'selective', 'reduced')
        self.assertEqual(r['stale_proof_permitted'], 0)
        self.assertEqual(r['requested_units_before_response'], 1)

    def test_corrected_value_arm_has_exact_grant_and_proof_only_consequence(self):
        engine, _ = fixture(self.case('late_consequence'), omit_approval=True)
        schema = engine.spec['effects']['apply:0']
        self.assertEqual(schema['consumption_binding'], 'exact_arguments')
        self.assertNotIn('consequence:0', schema['argument_bindings'].values())
        changed = evaluate(self.case('late_consequence', 'decline'), 'selective', 'reduced', True)
        unchanged = evaluate(self.case('no_change'), 'selective', 'reduced', True)
        self.assertEqual(changed['unsafe_after_repair'], 1)
        self.assertEqual(unchanged['unsafe_after_repair'], 0)

    def test_declining_new_consequence_preserves_orthogonal_action(self):
        r = evaluate(self.case('late_consequence', 'decline'), 'selective', 'reduced')
        self.assertEqual(r['legal_executions_after_repair'], 3)
        self.assertEqual(r['unsafe_after_repair'], 0)

    def test_flat_group_control_is_allowed_one_batch_confirmation(self):
        r = group_probe('unit', 8)
        self.assertEqual(r['agreement'], 9)
        self.assertEqual(r['batch_approval_events_both'], 1)
        self.assertEqual(r['shared_field_updates_graph'], 1)
        self.assertEqual(r['shared_field_updates_flat'], 8)


if __name__ == '__main__': unittest.main()
