import copy
import json
from types import SimpleNamespace
import unittest

import guided_revision as g
import retail_revision_cases as c
from original_acg_maintenance import OriginalACGMaintenance
from test_task_maintenance import Host, envelope
from acg.session import AuthorizationSession


class Tool:
    name = 'cancel_pending_order'
    info = {'mutates_state': True}
    openai_schema = {'type': 'function', 'function': {'name': name,
        'description': 'Cancel a pending order belonging to the authenticated user for a supported reason.',
        'parameters': {'type': 'object', 'properties': {'order_id': {'type': 'string'},
            'reason': {'type': 'string'}}, 'required': ['order_id', 'reason']}}}

    def __call__(self, **kwargs):
        raise AssertionError('Catalog inspection must not execute the native tool')


class OriginalMaintenanceTests(unittest.TestCase):
    def test_business_error_keeps_shared_review_but_confirmed_spec_defect_invalidates(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from retail_task_maintenance import RetailTaskMaintenance
        for kind in ('legitimate_denial', 'specification_error'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory, \
                 patch.dict(os.environ, {'ACG_REVIEW_CACHE_DIR': directory}):
                host, bridge, reviews = self.host()
                call = SimpleNamespace(name=Tool.name, arguments=envelope().calls[0].arguments)
                bridge.before_candidate([call])
                files = {p.name: p.read_bytes() for p in Path(directory).glob('*.json')}
                self.assertEqual(len(files), 1)
                life = bridge.lifecycles[Tool.name]
                bridge.observe_tool(call, {'error': 'business precondition failed'}, 'err1', error=True)
                self.assertEqual({p.name:p.read_bytes() for p in Path(directory).glob('*.json')}, files)
                queued = []
                with patch.object(life, 'inspect', return_value={'kind': kind}) as diagnose, \
                     patch.object(bridge, 'queue_issue', side_effect=lambda *args: queued.append(args)), \
                     patch.object(RetailTaskMaintenance, 'before_turn', return_value=None):
                    bridge.before_turn(SimpleNamespace(role='tool', content='error'), None)
                self.assertEqual(diagnose.call_count, 1)
                if kind == 'specification_error':
                    self.assertEqual(len(queued), 1)
                    self.assertFalse(list(Path(directory).glob('*.json')))
                    self.assertFalse(life.review_cache.records)
                else:
                    self.assertFalse(queued)
                    bridge.before_candidate([call])
                    self.assertEqual(len(reviews), 1)
                    # A different task reuses the same accepted review after a business error.
                    _, other, other_reviews = self.host()
                    other.before_candidate([call])
                    self.assertFalse(other_reviews)

    def test_only_spec_evidence_queues_diagnosis_without_erasing_review(self):
        host, bridge, reviews = self.host()
        call = SimpleNamespace(name=Tool.name, arguments=envelope().calls[0].arguments)
        bridge.before_candidate([call])
        life = bridge.lifecycles[Tool.name]
        records = copy.deepcopy(life.review_cache.records)
        for reason in ('response_not_exact_native_confirm', 'policy_refuted',
                       'candidate_argument_contract_failed', 'authorization_snapshot_changed_after_disclosure'):
            bridge.after_outcome(SimpleNamespace(decision='block', reason=reason,
                selected_candidate_id=None, audit_events=[{'reason': reason}]))
            self.assertFalse(bridge.runtime_feedback)
            self.assertFalse(bridge.extensions.runtime_feedback)
        bridge.after_outcome(SimpleNamespace(decision='block', reason='recovery_profile_missing',
            selected_candidate_id=None, audit_events=[]))
        self.assertEqual(life.review_cache.records, records)
        self.assertTrue(bridge.runtime_feedback)

    def test_all_seven_original_specs_keep_their_contracts(self):
        host = Host()
        profiles = {n: p for n, p in host.tool_manifest.manifest['tools'].items() if p.get('kind') == 'effect'}
        originals = {n: json.loads((g.pilot.ROOT / 'specs/retail' / p['effect_spec']).read_text())
                     for n, p in profiles.items()}
        host._load_spec = lambda profile, _: copy.deepcopy(next(originals[n] for n, p in profiles.items() if p == profile))
        tools = []
        for name, profile in profiles.items():
            tool = Tool()
            tool.name = name
            tool.openai_schema = {'type': 'function', 'function': {'name': name,
                'description': 'Offline interface fixture for ' + name,
                'parameters': {'type': 'object', 'properties': {k: {} for k in profile['argument_bindings']}}}}
            tools.append(tool)
        host.tools, host.domain_policy = tools, c.POLICY
        seen = []
        def reviewer(messages):
            payload = json.loads(messages[-1]['content']); seen.append(payload)
            return {'accepted': True, 'coverage': [{'source_id': s, 'rule_ids': []} for s in payload['sources']]}
        manifest = copy.deepcopy(host.tool_manifest.manifest)
        session = host.adapter.session
        bridge = OriginalACGMaintenance(host, {'mode': 'original_acg'},
            lambda _: self.fail('No repair expected'), reviewer)
        host.maintenance = bridge
        self.assertEqual(len(bridge.lifecycles), 7)
        for name in profiles:
            self.assertIsNone(bridge.before_candidate([SimpleNamespace(name=name, arguments={})]))
        self.assertEqual(len(seen), 7)
        self.assertEqual(bridge.specs, originals)
        self.assertEqual(host.tool_manifest.manifest, manifest)
        self.assertIs(host.adapter.session, session)
        self.assertIs(type(session), AuthorizationSession)

    def host(self, config=None, proposer=None, review=None):
        host = Host()
        host.tools = [Tool()]
        host.domain_policy = c.POLICY
        reviews = []
        def reviewer(messages):
            payload = json.loads(messages[-1]['content'])
            reviews.append(payload)
            if review:
                return review(payload)
            return {'accepted': True, 'coverage': [{'source_id': s, 'rule_ids': []}
                    for s in payload['sources']]}
        session = host.adapter.session
        bridge = OriginalACGMaintenance(host, config or {'mode': 'original_acg'},
            proposer or (lambda _: self.fail('Unexpected proposal')), reviewer)
        host.maintenance = bridge
        self.assertIs(host.adapter.session, session)
        self.assertIs(type(session), AuthorizationSession)
        return host, bridge, reviews

    def test_correct_original_is_reviewed_once_without_rule_or_session_change(self):
        host, bridge, reviews = self.host()
        call = SimpleNamespace(name=Tool.name, arguments=envelope().calls[0].arguments)
        self.assertEqual(bridge.specs[Tool.name], host.original)
        self.assertIsNone(bridge.before_candidate([call]))
        self.assertIsNone(bridge.before_candidate([call]))
        self.assertEqual(len(reviews), 1)
        packet=reviews[0]
        source=packet['tools'][Tool.name]['source_id']
        contract=json.loads(packet['sources'][source]['text'])
        self.assertNotIn('witness_projector_source',contract)
        self.assertIn('runtime_confirmation',contract)
        self.assertTrue(set(host.original['execution_metadata']['required_witnesses']) <= set(contract['observations']))
        self.assertIn('maintenance_boundary', contract)
        self.assertIn('evidence_interface', contract)
        self.assertNotIn('write_set',packet['candidate'].get('execution_metadata',{}))
        self.assertEqual(bridge.specs[Tool.name],host.original)
        self.assertNotIn('witness_projector_source',packet['tools'][Tool.name])
        self.assertEqual(bridge.revisions, {})
        self.assertEqual(bridge.specs[Tool.name], host.original)
        self.assertIs(type(host.adapter.session), AuthorizationSession)
        self.assertEqual(host.adapter.handle_candidate(envelope()).decision, 'ask_confirmation')

    def test_removed_tool_does_not_load_its_handwritten_specification(self):
        host = Host()
        host.tools, host.domain_policy = [Tool()], c.POLICY
        host._load_spec = lambda *a: self.fail('Removed tool must not preload its handwritten mapping')
        bridge = OriginalACGMaintenance(host,
            {'mode': 'original_acg', 'uncovered_tools': [Tool.name]},
            lambda _: self.fail('Construction is lazy'), lambda _: self.fail('No initial review'))
        self.assertEqual(bridge.lifecycles, {})
        self.assertEqual(bridge.specs, {})
        self.assertEqual(bridge.extensions.bundles, {})
        self.assertNotIn(Tool.name, host.tool_manifest.manifest['tools'])
        self.assertIn(Tool.name, bridge.extensions.catalog)

    def test_user_parameter_changes_do_not_become_domain_sources(self):
        host, bridge, reviews = self.host()
        before = copy.deepcopy(bridge.sources)
        for text in ['Cancel order A', 'Actually cancel order B', 'Only if my refund exceeds 200']:
            self.assertIsNone(bridge.before_turn(SimpleNamespace(role='user', content=text), None))
        self.assertEqual(reviews, [])
        self.assertEqual(bridge.sources, before)
        self.assertEqual(bridge.jobs, {})

    def test_missing_rule_is_found_before_dispatch_and_repaired_in_original_adapter(self):
        original = Host().original
        broken = copy.deepcopy(original)
        policy = broken['effects'][c.EFFECT]['policies'].pop(0)
        calls = []
        def proposer(messages):
            calls.append(messages)
            if len(calls) == 1:
                return {'queries': [{'tool': t, 'target': '*'} for t in ('sources', 'upstream', 'downstream')]}
            return {'proposal': {'diagnosis': 'repair', 'explanation': 'Restore policy requirement.',
                'next_step': 'Continue with normal confirmation.', 'spec': original,
                'evidence': ['policy'], 'source_links': {ref: ['policy'] for ref in g.entries(original)}}}
        def review(payload):
            found = any(p['id'] == policy['id'] for p in payload['candidate']['effects'][c.EFFECT]['policies'])
            return {'accepted': found, 'findings': [] if found else ['Required ownership policy missing'],
                    'coverage': [{'source_id': s, 'rule_ids': []} for s in payload['sources']]}
        host, bridge, reviews = self.host({'mode': 'original_acg', 'spec_overrides': {Tool.name: broken}}, proposer, review)
        call = SimpleNamespace(name=Tool.name, arguments=envelope().calls[0].arguments)
        self.assertIsNone(bridge.before_candidate([call]))
        self.assertEqual(bridge.specs[Tool.name], original)
        self.assertEqual(bridge.revisions[Tool.name], 1)
        self.assertGreaterEqual(len(reviews), 2)
        source_id = 'tool:' + Tool.name
        source_text = bridge.sources[Tool.name][source_id]['text']
        self.assertTrue(all(r['sources'][source_id]['text'] == source_text for r in reviews))
        # The proposer receives the very same interface through source queries.
        def contains_source(value):
            if isinstance(value, str):
                if value == source_text:
                    return True
                try:
                    decoded = json.loads(value)
                except (ValueError, TypeError):
                    return False
                return contains_source(decoded) if not isinstance(decoded, str) else decoded == source_text
            if isinstance(value, dict):
                return any(contains_source(v) for v in value.values())
            if isinstance(value, list):
                return any(contains_source(v) for v in value)
            return False
        self.assertTrue(contains_source(calls))
        ask = host.adapter.handle_candidate(envelope())
        self.assertEqual(ask.decision, 'ask_confirmation')
        done = host.adapter.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM',
                                               latest_visible_disclosure=ask.disclosure)
        self.assertEqual(done.decision, 'replay')
        self.assertEqual(done.outbound_bytes, envelope().calls[0].replay_bytes)


if __name__ == '__main__':
    unittest.main()
