import copy
import json
import unittest

from acg.core import ASK, AuthorizationClosureEngine, EffectRequest
from acg.executable_spec import manifest_entry, project_bundle, validate_bundle
from acg.manifest import ManifestCompiler


def fixture():
    catalog = {
        'change_address': dict(description='Change the address of an owned pending order.', mutates_state=True,
            parameters=dict(type='object', properties={'order_id': {'type': 'string'}, 'address': {'type': 'string'}}, required=['order_id', 'address'])),
        'read_order': dict(description='Read an order.', mutates_state=False,
            parameters=dict(type='object', properties={'order_id': {'type': 'string'}}, required=['order_id']),
            returns=dict(type='object', properties={'owner': {'type': 'string'}, 'status': {'type': 'string'}, 'address': {'type': ['string', 'null']}})),
        'read_user': dict(description='Read a user.', mutates_state=False,
            parameters=dict(type='object', properties={'user_id': {'type': 'string'}}, required=['user_id']))}
    bundle = dict(tool_name='change_address', witnesses={
        'current_user': {'context': 'authenticated_user_id'},
        'owner': dict(tool='read_order', arguments={'order_id': {'argument': 'order_id'}}, value_path='$.owner'),
        'status': dict(tool='read_order', arguments={'order_id': {'argument': 'order_id'}}, value_path='$.status'),
        'old_address': dict(tool='read_order', arguments={'order_id': {'argument': 'order_id'}}, value_path='$.address')},
        task_inputs={}, spec={
            'authorization_scope': {'namespace': 'order', 'arguments': ['order_id']},
            'execution_metadata': {'required_witnesses': ['current_user', 'owner', 'status', 'old_address'], 'context_commitments': []},
            'derivations': [dict(id='address_change', output='consequence', authority='confirm',
                expression={'op': 'record', 'fields': {'order': {'atom': 'order_id'}, 'before': {'atom': 'old_address'}, 'after': {'atom': 'address'}}})],
            'effects': {'change': dict(argument_bindings={'order_id': 'order_id', 'address': 'address'},
                proof_atoms=['consequence'], budget=1, policies=[
                    dict(id='owner', expression={'op': 'eq', 'args': [{'atom': 'current_user'}, {'atom': 'owner'}]}),
                    dict(id='pending', expression={'op': 'eq', 'args': [{'atom': 'status'}, {'const': 'pending'}]})])}})
    return bundle, catalog


def observation(order, owner='U', sequence=1, **extra):
    return dict(tool='read_order', arguments={'order_id': order}, result=dict(owner=owner, status='pending', address='A'),
                evidence_id='read-' + order + '-' + str(sequence), sequence=sequence, **extra)


class ExecutableSpecTests(unittest.TestCase):
    def test_generated_manifest_needs_no_reference_spec(self):
        bundle, catalog = fixture()
        self.assertEqual(validate_bundle(bundle, catalog), {'accepted': True, 'findings': []})
        entry = manifest_entry(bundle)
        self.assertEqual(entry['generated_tool'], 'change_address')
        request = ManifestCompiler({'tools': {'change_address': entry}}).compile_candidate(
            tool_name='change_address', arguments={'order_id': 'O1', 'address': 'B'}, runtime_mutation_signal=True)
        self.assertEqual(request.request, EffectRequest('change', {'order_id': 'O1', 'address': 'B'}))

    def test_exact_resource_matching_latest_observation_and_null_are_preserved(self):
        bundle, _ = fixture()
        older = observation('O1')
        newer = observation('O1', sequence=2)
        newer['result']['address'] = None
        wrong_order = observation('O2', owner='WRONG', sequence=10)
        result = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, [older, wrong_order, newer],
                                context={'authenticated_user_id': 'U'})
        self.assertFalse(result.missing)
        self.assertEqual(result.fields['owner'], 'U')
        self.assertIsNone(result.fields['old_address'])
        self.assertEqual(result.evidence_ids, ('host-context:authenticated_user_id', 'read-O1-2'))

    def test_missing_observation_deduplicates_read_request(self):
        bundle, _ = fixture()
        result = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, [observation('O2')])
        self.assertNotIn('owner', result.fields)
        self.assertNotIn('current_user', result.fields)
        self.assertEqual(len(result.read_requests), 1)
        self.assertEqual(result.read_requests[0]['tool'], 'read_order')
        self.assertEqual(result.read_requests[0]['arguments'], {'order_id': 'O1'})
        self.assertEqual(set(result.read_requests[0]['witnesses']), {'owner', 'status', 'old_address'})
        self.assertEqual(result.findings, ())

    def test_invalid_latest_observation_does_not_resurrect_older_evidence(self):
        bundle, _ = fixture()
        for invalid in [dict(valid=False), dict(error=True), dict(evidence_id='')]:
            with self.subTest(invalid=invalid):
                newer = observation('O1', sequence=2)
                newer.update(invalid)
                result = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, [observation('O1'), newer])
                self.assertNotIn('owner', result.fields)
                self.assertIn('owner', result.missing)
                self.assertEqual(result.findings, ())

    def test_real_observation_mapping_failures_are_reported_without_private_values(self):
        cases = [
            ({'wrong_field': 'PRIVATE'}, '$.owner', 'KeyError', 'object', ['wrong_field']),
            ({'owner': 'PRIVATE'}, '$.owner.id', 'TypeError', 'object', ['owner']),
            ('PRIVATE', '$.owner', 'TypeError', 'string', []),
            ({'owner': []}, '$.owner[0]', 'IndexError', 'object', ['owner']),
            ({'owner': 'PRIVATE'}, '$.owner[*]', 'TypeError', 'object', ['owner']),
        ]
        for result, path, error_type, result_type, keys in cases:
            with self.subTest(path=path, result_type=result_type):
                bundle, _ = fixture()
                bundle['witnesses'] = {'owner': bundle['witnesses']['owner']}
                bundle['witnesses']['owner']['value_path'] = path
                observed = observation('O1')
                observed['result'] = result
                projected = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, [observed])
                self.assertNotIn('owner', projected.fields)
                self.assertEqual(projected.missing, ('owner',))
                self.assertEqual(len(projected.read_requests), 1)
                self.assertEqual(len(projected.findings), 1)
                self.assertNotIn('PRIVATE', projected.findings[0])
                finding = json.loads(projected.findings[0])
                self.assertEqual(finding, dict(issue='observed_result_mapping_failed', witness='owner',
                    tool='read_order', value_path=path, error_type=error_type,
                    result_type=result_type, result_fields=keys))

    def test_missing_or_invalid_observation_is_not_reported_as_specification_error(self):
        bundle, _ = fixture()
        empty_record = observation('O1')
        del empty_record['result']
        for observations in [[], [observation('O2')], [empty_record], [observation('O1', error=True)]]:
            with self.subTest(observations=observations):
                projected = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, observations)
                self.assertEqual(projected.findings, ())
                self.assertIn('owner', projected.missing)

    def test_witness_queries_follow_dependency_order(self):
        bundle, catalog = fixture()
        bundle['witnesses']['profile'] = dict(tool='read_user', arguments={'user_id': {'witness': 'owner'}}, value_path='$')
        bundle['spec']['execution_metadata']['required_witnesses'].append('profile')
        self.assertTrue(validate_bundle(bundle, catalog)['accepted'])
        args = {'order_id': 'O1', 'address': 'B'}
        self.assertNotIn('read_user', [r['tool'] for r in project_bundle(bundle, args, []).read_requests])
        result = project_bundle(bundle, args, [observation('O1')])
        self.assertEqual(result.read_requests, ({'tool': 'read_user', 'arguments': {'user_id': 'U'}, 'witnesses': ['profile']},))

    def test_wildcard_keeps_collection_type_for_zero_one_and_many_results(self):
        bundle, catalog = fixture()
        bundle['witnesses']['amounts'] = dict(tool='read_order', arguments={'order_id': {'argument': 'order_id'}}, value_path='$.payments[*].amount')
        bundle['spec']['execution_metadata']['required_witnesses'].append('amounts')
        catalog['read_order']['returns']['properties']['payments'] = dict(type='array', items=dict(type='object', properties={'amount': {'type': 'number'}}))
        self.assertTrue(validate_bundle(bundle, catalog)['accepted'])
        for amounts in [[], [100], [100, 200]]:
            with self.subTest(amounts=amounts):
                observed = observation('O1')
                observed['result']['payments'] = [{'amount': amount} for amount in amounts]
                projected = project_bundle(bundle, {'order_id': 'O1', 'address': 'B'}, [observed])
                self.assertEqual(projected.fields['amounts'], amounts)

    def test_structural_failures_are_rejected(self):
        def mutate(which, b, c):
            if which == 'write-as-read': b['witnesses']['owner']['tool'] = 'change_address'
            elif which == 'unknown-field': b['witnesses']['owner']['value_path'] = '$.fabricated'
            elif which == 'unknown-argument': b['witnesses']['owner']['arguments']['order_id'] = {'argument': 'unknown'}
            elif which == 'unknown-context': b['witnesses']['current_user'] = {'context': 'is_authorized'}
            elif which == 'cycle': b['witnesses']['owner']['arguments']['order_id'] = {'witness': 'owner'}
            elif which == 'atom-collision': b['witnesses']['address'] = b['witnesses'].pop('old_address')
            elif which == 'no-confirm': b['spec']['derivations'][0]['authority'] = 'inherit'
            elif which == 'fact-proof': b['spec']['effects']['change']['proof_atoms'].append('status')
            elif which == 'fake-operator': b['spec']['derivations'][0]['expression'] = {'op': 'python_eval', 'args': []}
            elif which == 'missing-evidence': b['spec']['execution_metadata']['required_witnesses'].remove('owner')
            elif which == 'swapped-arguments': b['spec']['effects']['change']['argument_bindings']['order_id'] = 'address'
            elif which == 'unknown-scope': b['spec']['authorization_scope']['arguments'] = ['unknown']
            elif which == 'refreshed-grant': b['spec']['effects']['change']['budget'] = 5
            elif which == 'unregistered-write': del c['change_address']
        cases = ['write-as-read', 'unknown-field', 'unknown-argument', 'unknown-context', 'cycle', 'atom-collision',
                 'no-confirm', 'fact-proof', 'fake-operator', 'missing-evidence', 'swapped-arguments', 'unknown-scope',
                 'refreshed-grant', 'unregistered-write']
        for case in cases:
            with self.subTest(case=case):
                bundle, catalog = fixture()
                mutate(case, bundle, catalog)
                self.assertFalse(validate_bundle(bundle, catalog)['accepted'])

    def test_generated_fields_do_not_create_user_authority(self):
        bundle, _ = fixture()
        args = {'order_id': 'O1', 'address': 'B'}
        projection = project_bundle(bundle, args, [observation('O1')], context={'authenticated_user_id': 'U'})
        engine = AuthorizationClosureEngine(bundle['spec'])
        engine.ingest_event(dict(event_type='witness', fields=projection.fields, evidence_ids=list(projection.evidence_ids)))
        engine.ingest_event(dict(event_type='proposal', fields=args, evidence_ids=['actor-proposal']))
        self.assertFalse(engine.bindings['consequence'].authorized)
        self.assertEqual(engine.prepare(EffectRequest('change', args)).decision, ASK)

    def test_task_values_are_typed_and_do_not_modify_domain_bundle(self):
        bundle, catalog = fixture()
        bundle['task_inputs']['minimum'] = dict(type=['number', 'null'], description='Current user refund minimum.', default=None)
        bundle['spec']['execution_metadata']['required_witnesses'].append('minimum')
        self.assertTrue(validate_bundle(bundle, catalog)['accepted'])
        snapshot = copy.deepcopy(bundle)
        args = {'order_id': 'O1', 'address': 'B'}
        self.assertIsNone(project_bundle(bundle, args, []).fields['minimum'])
        self.assertEqual(project_bundle(bundle, args, [], task_values={'minimum': 200}).fields['minimum'], 200)
        with self.assertRaises(ValueError):
            project_bundle(bundle, args, [], task_values={'minimum': 'allow every action'})
        with self.assertRaises(ValueError):
            project_bundle(bundle, args, [], task_values={'minimum': True})
        self.assertEqual(bundle, snapshot)
        bundle['task_inputs']['minimum']['expression'] = {'const': True}
        self.assertFalse(validate_bundle(bundle, catalog)['accepted'])


if __name__ == '__main__':
    unittest.main()
