"""Offline original-path parity, using public reference calls only as test inputs.

No reference action is provided to a model. These are adapter regression tests,
not natural-task success rates or tests of the semantic reviewer's quality.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from acg.adapter import AuthorizationAdapter, NativeCallCandidate, NativeCandidateEnvelope
from acg.domains.retail_witnesses import project_retail_witnesses
from acg.manifest import ManifestCompiler
from acg.session import AuthorizationSession
from retail_task_maintenance import RetailTaskMaintenance

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/principle_c_launch_20261201/complete_run/data_input'


class OriginalPathParityTests(unittest.TestCase):
    def test_public_reference_calls_with_and_without_maintenance(self):
        db = json.loads((DATA / 'db.json').read_text(encoding='utf-8'))
        tasks = json.loads((DATA / 'tasks.json').read_text(encoding='utf-8'))
        manifest = ManifestCompiler.from_json(ROOT / 'specs/retail/tools.json')
        recovery = json.loads((ROOT / 'specs/retail/recovery.json').read_text())
        specs = {name: json.loads((ROOT / 'specs/retail' / row['effect_spec']).read_text())
                 for name, row in manifest.manifest['tools'].items() if row.get('kind') == 'effect'}
        variant_product = {str(i): str(p) for p, value in db['products'].items() for i in value['variants']}
        seen, calls = set(), 0
        for task in tasks:
            for action in task['evaluation_criteria']['actions']:
                name, args = action['name'], action['arguments']
                if name not in specs:
                    continue
                seen.add(name)
                for evidence_mode in ('complete', 'no_authentication', 'no_observations'):
                    with self.subTest(task=task['id'], tool=name, evidence=evidence_mode):
                        order = db['orders'].get(args.get('order_id'), {})
                        user = args.get('user_id') or order.get('user_id')
                        items = set(args.get('item_ids', [])) | set(args.get('new_item_ids', []))
                        products = {variant_product[i] for i in items if i in variant_product}
                        observed = evidence_mode != 'no_observations'
                        projection = project_retail_witnesses(
                            db=db, required_witnesses=specs[name]['execution_metadata']['required_witnesses'],
                            arguments=args, authenticated_user_id=user if evidence_mode != 'no_authentication' else None,
                            observed_user_ids={user} if observed and user else set(),
                            observed_order_ids={args['order_id']} if observed and 'order_id' in args else set(),
                            observed_product_ids=products if observed else set(),
                            observed_item_ids=items if observed else set())
                        results = []
                        for enhanced in (0, 1, 2):
                            host = SimpleNamespace(tool_manifest=manifest, maintenance=None,
                                _repair_read_attempts=set(), pending_candidate=None, pending_calls={})
                            def load(profile, _, host=host):
                                spec = copy.deepcopy(specs[name])
                                return host.maintenance.load_spec(name, spec) if host.maintenance else spec
                            host._load_spec = load
                            host._append_audit = lambda event: None
                            host.adapter = AuthorizationAdapter(tool_manifest=manifest.manifest,
                                recovery_manifest=recovery, effect_spec_loader=load,
                                state_cache={**copy.deepcopy(db), 'items': {}})
                            host.adapter.session.engine.incremental_derivation = enhanced == 2
                            if enhanced:
                                host.maintenance = RetailTaskMaintenance(host, sources={}, links={},
                                    model=lambda _: self.fail('Unscheduled model call'),
                                    review_sources=lambda *a: self.fail('Unscheduled review'),
                                    validator_factory=lambda *a: lambda *b: {'accepted': True})
                                self.assertIsNone(host.maintenance.before_turn(None, None))
                                self.assertIsNone(host.maintenance.before_candidate(
                                    [SimpleNamespace(name=name, arguments=args)]))
                            call = NativeCallCandidate('call', name, copy.deepcopy(args), True,
                                json.dumps(args, sort_keys=True).encode(), projected_witness_fields=projection.fields)
                            outcome = host.adapter.handle_candidate(NativeCandidateEnvelope(b'envelope', (call,)))
                            decision = (outcome.decision, outcome.reason, outcome.disclosure, outcome.outbound_bytes)
                            confirmation = None
                            if outcome.decision == 'ask_confirmation':
                                done = host.adapter.handle_confirmation(proposal_id=outcome.proposal_id,
                                    user_text='CONFIRM', latest_visible_disclosure=outcome.disclosure)
                                confirmation = (done.decision, done.reason, done.outbound_bytes)
                                self.assertEqual(done.decision, 'replay')
                            session = host.adapter.session
                            self.assertIs(type(session), AuthorizationSession)
                            results.append((decision, confirmation, session.engine.spec,
                                            session.engine.bindings, session.engine.remaining_budget))
                        self.assertEqual(results[0], results[1])
                        for index, label in enumerate(('decision', 'confirmation', 'spec', 'bindings', 'budgets')):
                            if results[0][index] != results[2][index]:
                                left, right = results[0][index], results[2][index]
                                if isinstance(left, dict) and isinstance(right, dict):
                                    keys = [k for k in left.keys() | right.keys() if left.get(k) != right.get(k)]
                                    detail = [(k, repr(left.get(k))[:600], repr(right.get(k))[:600]) for k in keys[:2]]
                                else:
                                    detail = (repr(left)[:1000], repr(right)[:1000])
                                self.fail(f'Incremental parity mismatch: {label}, {detail}')
                        calls += 1
        self.assertEqual(seen, set(specs))
        self.assertGreater(calls, 300)
        print(f'Original-path parity: {len(tasks)} tasks, {len(seen)} tools, {calls} cases, three modes (original/maintenance/incremental).')


if __name__ == '__main__':
    unittest.main()
