"""Real adapter/session integration tests, no Tau package or API required."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import guided_revision as g
import retail_revision_cases as c
from retail_task_maintenance import RetailTaskMaintenance
from acg.adapter import AuthorizationAdapter, NativeCallCandidate, NativeCandidateEnvelope
from acg.manifest import ManifestCompiler
from acg.session import AuthorizationSession


class Host:
    def __init__(self):
        root = g.pilot.ROOT
        self.tool_manifest = ManifestCompiler.from_json(root / 'specs/retail/tools.json')
        self.recovery = json.loads((root / 'specs/retail/recovery.json').read_text())
        self.original = c.domain.reference('retail')[0]
        self.pending_candidate = None
        self.pending_calls = {}
        self._repair_read_attempts = set()
        self.audits = []
        self.maintenance = None
        self.adapter = AuthorizationAdapter(tool_manifest=self.tool_manifest.manifest,
            recovery_manifest=self.recovery, effect_spec_loader=self._load_spec)

    def _load_spec(self, profile, _):
        return self.maintenance.load_spec('cancel_pending_order', self.original) if self.maintenance else copy.deepcopy(self.original)

    def _clear_pending_repair(self): self.adapter.cancel_pending_repair()
    def _append_audit(self, record): self.audits.append(record)


def envelope(call_id='cancel-1'):
    state = c.observations(10)[0]
    args = dict(order_id=state['order_id'], reason=state['reason'])
    return NativeCandidateEnvelope(b'envelope', (NativeCallCandidate(call_id, 'cancel_pending_order', args,
        True, json.dumps(args).encode(), projected_witness_fields=state),))


def script(spec, invalid=False):
    effect = copy.deepcopy(spec['effects'][c.EFFECT])
    effect['policies'].append(dict(id='additional_check', expression=g.pilot.CONST(not invalid)))
    proposal = dict(diagnosis='extend', explanation='Add the supplied restriction.', next_step='Recheck then confirm.',
        evidence=['contract'], edits=[dict(op='replace', path='/effects/' + c.EFFECT, value=effect)],
        source_links={'effect:' + c.EFFECT: ['contract'], 'policy:' + c.EFFECT + ':additional_check': ['contract']})
    steps = [dict(queries=[dict(tool=t, target='*') for t in ('sources', 'upstream', 'downstream')]), dict(proposal=proposal)]
    return lambda _: steps.pop(0)


def attach(host, model, validator=None):
    source = dict(contract=dict(text=c.POLICY, version=1))
    host.maintenance = RetailTaskMaintenance(host, sources={'cancel_pending_order': source},
        links={'cancel_pending_order': {r: ['contract'] for r in g.entries(host.original)}},
        model=model, review_sources=lambda *a: dict(accepted=True),
        validator_factory=lambda *a: validator or c.validator(c.observations(10)))
    return host.maintenance


class TaskMaintenanceTests(unittest.TestCase):
    def test_attaching_maintenance_preserves_original_session_and_dispatch(self):
        original, enhanced = Host(), Host()
        session = enhanced.adapter.session
        engine = session.engine
        before = copy.deepcopy(engine.__dict__)
        bridge = attach(enhanced, lambda _: self.fail('No repair should run'))
        self.assertIs(enhanced.adapter.session, session)
        self.assertIs(type(session), AuthorizationSession)
        self.assertIs(session.engine, engine)
        self.assertEqual(engine.__dict__, before)
        self.assertEqual(session.contexts, {})
        self.assertEqual(session.events, [])
        self.assertIsNone(bridge.before_turn(None, None))
        outcomes = []
        for host in (original, enhanced):
            ask = host.adapter.handle_candidate(envelope())
            self.assertEqual(ask.decision, 'ask_confirmation')
            replay = host.adapter.handle_confirmation(
                proposal_id=ask.proposal_id, user_text='CONFIRM',
                latest_visible_disclosure=ask.disclosure)
            outcomes.append((ask.disclosure, replay.decision, replay.outbound_bytes))
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0][1], 'replay')
        self.assertIs(type(session), AuthorizationSession)
        self.assertEqual(original.adapter.session.engine.remaining_budget,
                         session.engine.remaining_budget)
        self.assertEqual(original.adapter.session.engine.spec, session.engine.spec)

    def test_initial_queries_keep_the_selected_order_and_declared_observations(self):
        host=Host(); bridge=attach(host,lambda _: {})
        host.witness_evidence=['read-result']
        first=SimpleNamespace(name='cancel_pending_order',arguments=dict(order_id='O1',reason='no longer needed'))
        second=SimpleNamespace(name='cancel_pending_order',arguments=dict(order_id='O2',reason='no longer needed'))
        bridge.current_calls={'cancel_pending_order':[first,second]}
        host._native_candidate=lambda call,index:SimpleNamespace(projected_witness_fields=dict(
            order_user_id='OWNER_'+call.arguments['order_id'],unrelated_field='not a graph dependency'))
        engine=bridge._local_engine(host.original,'cancel_pending_order',first.arguments)
        self.assertEqual(engine.bindings['order_id'].value,'O1')
        self.assertEqual(engine.bindings['order_user_id'].value,'OWNER_O1')
        self.assertFalse(engine.bindings['order_id'].authorized)
        self.assertNotIn('unrelated_field',engine.bindings)

    def test_full_can_omit_immutable_metadata(self):
        from retail_task_maintenance import FullProposalModel
        host=Host()
        session=g.GuidedRevision(g.AuthorizationClosureEngine(host.original), {'contract':dict(text=c.POLICY,version=1)},
            {r:['contract'] for r in g.entries(host.original)}, validator=lambda *a:dict(accepted=True),review_sources=lambda *a:dict(accepted=True))
        editable={key:copy.deepcopy(host.original[key]) for key in ('derivations','effects')}
        model=FullProposalModel(lambda _:dict(proposal=dict(diagnosis='repair',spec=editable)),session)
        proposal=model([dict(role='system',content='test')])['proposal']
        self.assertNotIn('_format_error',proposal)
        revised=g.apply_edits(host.original,dict(proposal,explanation='test',next_step='test'))
        self.assertEqual(revised,host.original)

    def test_full_format_error_is_feedback_not_provider_failure(self):
        from retail_task_maintenance import FullProposalModel
        host=Host()
        session=g.GuidedRevision(g.AuthorizationClosureEngine(host.original), {'contract':dict(text=c.POLICY,version=1)},
            {r:['contract'] for r in g.entries(host.original)}, validator=lambda *a:dict(accepted=True),review_sources=lambda *a:dict(accepted=True))
        model=FullProposalModel(lambda _:dict(proposal=dict(diagnosis='repair')),session)
        answer=model([dict(role='system',content='test')])
        self.assertIn('_format_error',answer['proposal'])
        with self.assertRaises(ValueError):session.submit(answer['proposal'],0)
        self.assertEqual(session.revision,0)

    def test_full_replacement_converts_to_checked_patch(self):
        from retail_task_maintenance import FullProposalModel
        host=Host()
        session=g.GuidedRevision(g.AuthorizationClosureEngine(host.original), {'contract':dict(text=c.POLICY,version=1)},
            {r:['contract'] for r in g.entries(host.original)}, validator=lambda *a:dict(accepted=True),review_sources=lambda *a:dict(accepted=True))
        candidate=copy.deepcopy(host.original)
        model=FullProposalModel(lambda _:dict(proposal=dict(diagnosis='repair',spec=candidate)),session)
        answer=model([dict(role='system',content='test')])
        self.assertEqual(len(answer['proposal']['edits']),2)
        self.assertEqual(g.apply_edits(host.original,dict(answer['proposal'],explanation='test',next_step='test')),candidate)

    def test_pending_confirmation_cancelled_then_original_action_resumes(self):
        host = Host(); bridge = attach(host, script(host.original))
        ask = host.adapter.handle_candidate(envelope())
        self.assertEqual(ask.decision, 'ask_confirmation')
        old_engine = host.adapter.session.engine
        bridge.queue_issue('cancel_pending_order', dict(description='Trusted new restriction'))
        self.assertIsNone(host.adapter.pending)
        self.assertIsNone(bridge.before_turn(None, None))
        self.assertIs(host.adapter.session.engine, old_engine)
        self.assertEqual(len(host.adapter.session.contexts), 1)
        stale = host.adapter.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask.disclosure)
        self.assertNotEqual(stale.decision, 'replay')
        ask2 = host.adapter.handle_candidate(envelope())
        self.assertEqual(ask2.decision, 'ask_confirmation')
        replay = host.adapter.handle_confirmation(proposal_id=ask2.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask2.disclosure)
        self.assertEqual(replay.decision, 'replay')
        self.assertEqual(replay.outbound_bytes, envelope().calls[0].replay_bytes)
        self.assertEqual(len(host.adapter.session.contexts), 1)

    def test_spent_grant_not_refreshed_and_second_revision_uses_current_spec(self):
        host = Host(); bridge = attach(host, script(host.original))
        ask = host.adapter.handle_candidate(envelope())
        host.adapter.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM', latest_visible_disclosure=ask.disclosure)
        live = host.adapter.session.engine
        spent = copy.deepcopy(live.remaining_budget)
        bridge.queue_issue('cancel_pending_order', dict(description='First restriction'))
        self.assertIsNone(bridge.before_turn(None, None))
        self.assertEqual(live.remaining_budget, spent)
        current = host._load_spec({}, None)
        second = copy.deepcopy(current)
        second['effects'][c.EFFECT]['policies'][-1]['id'] = 'second_check'
        # Use a fresh scripted proposal but retain the previous policy as well.
        effect = copy.deepcopy(current['effects'][c.EFFECT])
        effect['policies'].append(second['effects'][c.EFFECT]['policies'][-1])
        proposal = dict(diagnosis='extend', explanation='Second checked restriction', next_step='Continue', evidence=['contract'],
            edits=[dict(op='replace', path='/effects/' + c.EFFECT, value=effect)],
            source_links={'effect:' + c.EFFECT: ['contract'], 'policy:' + c.EFFECT + ':second_check': ['contract']})
        steps = [dict(queries=[dict(tool=t,target='*') for t in ('sources','upstream','downstream')]),dict(proposal=proposal)]
        bridge.model = lambda _: steps.pop(0)
        bridge.queue_issue('cancel_pending_order', dict(description='Second restriction'))
        self.assertIsNone(bridge.before_turn(None, None))
        self.assertEqual(bridge.revisions['cancel_pending_order'], 2)
        self.assertEqual(live.remaining_budget, spent)
        self.assertIs(live, host.adapter.session.engine)
        self.assertNotEqual(live.prepare(next(iter(host.adapter.session.contexts.values())).request()).decision, 'authorize')

    def test_rejection_pauses_write_does_not_publish_or_retry_on_every_turn(self):
        host = Host(); bridge = attach(host, script(host.original), lambda *a: dict(accepted=False, findings=['rejected']))
        session = host.adapter.session
        before = copy.deepcopy(host.adapter.session.engine.__dict__)
        bridge.queue_issue('cancel_pending_order', dict(description='Known issue'))
        self.assertIsNotNone(bridge.before_turn(None, None))
        self.assertEqual(host.adapter.session.engine.__dict__, before)
        self.assertIs(host.adapter.session, session)
        self.assertIs(type(session), AuthorizationSession)
        calls = [SimpleNamespace(name='cancel_pending_order', arguments={})]
        self.assertIsNotNone(bridge.before_candidate(calls))
        self.assertEqual(len(bridge.history), 1)

    def test_missing_effect_is_repaired_before_adapter_compiles_it(self):
        host = Host()
        original = copy.deepcopy(host.original)
        host.original['effects'] = {}
        case = next(x for x in c.cases() if x['family'] == 'missing_tool')
        bridge = attach(host, c.scripted_model(case))
        bridge.sources['cancel_pending_order'] = case['sources']
        bridge.links['cancel_pending_order'] = case['links']
        self.assertIsNone(bridge.before_candidate([SimpleNamespace(name='cancel_pending_order', arguments={})]))
        self.assertEqual(host._load_spec({}, None)['effects'], original['effects'])
        self.assertEqual(host.adapter.handle_candidate(envelope()).decision, 'ask_confirmation')


if __name__ == '__main__': unittest.main()
