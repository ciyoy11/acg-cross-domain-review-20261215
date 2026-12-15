"""No API: real Retail adapter + maintenance + graph + generated witness wiring."""
import copy
import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tau_oneshot_plan import generate_oneshot
from domain_lambda import bundle_entries
from original_acg_maintenance import OriginalACGMaintenance
from review_support import ReviewCache
from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools
from test_tau_oneshot_plan import observe, actions

ADDRESS = 'modify_pending_order_address'


def address_bundle(tools):
    native = next(t for t in tools if t.name == ADDRESS)
    params = native.openai_schema['function']['parameters']['required']
    atom = lambda x: {'atom': x}
    return {'tool_name': ADDRESS, 'task_inputs': {}, 'witnesses': {
        'current_user': {'context': 'authenticated_user_id'},
        'owner': {'tool': 'get_order_details', 'arguments': {'order_id': {'argument': 'order_id'}}, 'value_path': '$.user_id'},
        'status': {'tool': 'get_order_details', 'arguments': {'order_id': {'argument': 'order_id'}}, 'value_path': '$.status'},
        'old_address': {'tool': 'get_order_details', 'arguments': {'order_id': {'argument': 'order_id'}}, 'value_path': '$.address'}},
        'spec': {'authorization_scope': {'namespace': 'order', 'arguments': ['order_id']},
            'execution_metadata': {'required_witnesses': ['current_user', 'owner', 'status', 'old_address'], 'context_commitments': []},
            'derivations': [{'id': 'address_change', 'output': 'consequence', 'authority': 'confirm',
                'expression': {'op': 'record', 'fields': {**{p: atom(p) for p in params}, 'before': atom('old_address')}}}],
            'effects': {'change': {'argument_bindings': {p:p for p in params}, 'proof_atoms': ['consequence'], 'budget': 1,
                'policies': [{'id': 'owner', 'expression': {'op': 'eq', 'args': [atom('current_user'), atom('owner')]}},
                    {'id': 'pending', 'expression': {'op': 'eq', 'args': [atom('status'), {'const': 'pending'}]}}]}}}}


def build_host(tmp_path, *, missing=True, missing_tool=ADDRESS, generated_bundle=None):
    db = _make_stub_retail_db(tmp_path)
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools
    _, policy = _retail_tools()
    tools = list(RetailTools(RetailDB.model_validate_json(db.read_text())).get_tools().values())
    bundle = generated_bundle(tools) if generated_bundle else address_bundle(tools)
    proposals, reviews = [], []
    def model(messages):
        proposals.append(copy.deepcopy(messages))
        if len(proposals) % 2:
            return {'queries': [{'tool': t, 'target': '*'} for t in ['sources', 'upstream', 'downstream']]}
        return {'proposal': {'diagnosis': 'extend', 'explanation': 'Compile the published address contract.',
            'evidence': ['policy'], 'bundle': bundle,
            'source_links': {r: ['policy', 'tool:'+ADDRESS] for r in bundle_entries(bundle)}}}
    def reviewer(messages):
        data = json.loads(messages[-1]['content']); reviews.append(data)
        if 'slots' in data: return {'updates': []}
        return {'accepted': True, 'findings': [], 'covered_sources': list(data['sources']),
            'coverage': [{'source_id': s, 'rule_ids': []} for s in data['sources']]}
    def factory(agent):
        return OriginalACGMaintenance(agent, {'mode': 'original_acg',
            'uncovered_tools': [missing_tool] if missing else []}, model, reviewer)
    factory.resets_original_manifest = True
    factory.incremental_runtime = True
    a = TauRetailACGAgent(tools, policy, 'offline', {}, db, tmp_path/'audit.jsonl',
                         maintenance_factory=factory, graph_mode='oneshot')
    return a, json.loads(db.read_text()), proposals, reviews, bundle


def call(name, args, cid='w'):
    return ToolCall(id=cid, name=name, arguments=args, requestor='assistant')


def full_address(a):
    required = next(t for t in a.tools if t.name == ADDRESS).openai_schema['function']['parameters']['required']
    return {k: '#W1' if k == 'order_id' else 'B' for k in required}


def test_partial_plan_builds_missing_spec_then_reads_real_witness_without_authority(tmp_path):
    a, db, builds, reviews, bundle = build_host(tmp_path)
    observe(a, db, orders=False)
    assert ADDRESS not in a.recovery_manifest['tools']
    assert 'analyze_actions' not in a.maintenance.extensions.catalog
    a.oneshot_plan.submit(actions())
    assert len(builds) == 2
    assert a.maintenance.extensions.revisions[ADDRESS] == 1
    advice, read = a.oneshot_plan.analyze()
    assert read.tool_name == 'get_order_details' and read.arguments == {'order_id': '#W1'}
    assert not a.adapter.session.contexts and not a.adapter.session.engine.remaining_budget
    state = a.get_init_state()  # resets all runtime; do not carry a previous session's grants
    observe(a, db, orders=False)
    a.oneshot_plan.submit(actions())
    _, read = a.oneshot_plan.analyze()
    message = a.oneshot_plan.read_message(read)
    state.messages.append(message)
    a._observe_one_tool(ToolMessage(role='tool', id=message.tool_calls[0].id,
        content=json.dumps(db['orders']['#W1']), error=False), state)
    advice, again = a.oneshot_plan.analyze()
    c = a.oneshot_plan.controller
    option = next(o for o in c._build_planner_obligations()[0] if o.obligation_id == 'a1').options[0]
    fields = c._project_witnesses(option, c._observed_snapshot())
    assert fields['owner'] == 'u1' and fields['status'] == 'pending'
    assert not advice['missing']['a1']
    assert again is None
    assert not a.adapter.session.contexts
    # Missing transition metadata is not promoted to a safety proof.
    assert a.recovery_manifest['tools'][ADDRESS].get('predicted_transition') is None


def test_generated_action_still_requires_confirmation_and_ownership(tmp_path):
    from acg.adapter import NativeCandidateEnvelope
    a, db, builds, _, _ = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    a.maintenance.observe_tool(SimpleNamespace(name='get_order_details', arguments={'order_id': '#W1'}),
                              db['orders']['#W1'], 'read1')
    native = a._native_candidate(call(ADDRESS, full_address(a)), 0)
    out = a.adapter.handle_candidate(NativeCandidateEnvelope(b'write', (native,)))
    assert out.decision == 'ask_confirmation'
    a.adapter.cancel_pending_repair()
    other = copy.deepcopy(db['orders']['#W1']); other['user_id'] = 'someone_else'
    a.maintenance.observe_tool(SimpleNamespace(name='get_order_details', arguments={'order_id': '#W1'}), other, 'read2')
    native = a._native_candidate(call(ADDRESS, full_address(a)), 0)
    out = a.adapter.handle_candidate(NativeCandidateEnvelope(b'write', (native,)))
    assert out.decision != 'replay' and out.decision != 'ask_confirmation'
    assert len(builds) == 2


def test_invalid_plan_never_spends_construction_calls(tmp_path):
    a, _, builds, reviews, _ = build_host(tmp_path)
    payload = actions(); payload['actions'][1]['known_args']['not_a_native_parameter'] = 1
    with pytest.raises(Exception): a.oneshot_plan.submit(payload)
    assert not builds and not reviews


def test_review_cache_shared_across_tasks_not_observations_or_grants(tmp_path, monkeypatch):
    monkeypatch.setenv('ACG_REVIEW_CACHE_DIR', str(tmp_path/'reviews'))
    a, db, _, reviews, _ = build_host(tmp_path, missing=False)
    observe(a, db); a.oneshot_plan.submit(actions())
    assert len(reviews) == 2
    second = tmp_path/'second'; second.mkdir()
    b, db2, builds2, reviews2, _ = build_host(second, missing=False)
    assert not b.observed_order_ids and not b.adapter.session.contexts
    observe(b, db2); b.oneshot_plan.submit(actions())
    assert not builds2 and not reviews2
    assert not b.adapter.session.contexts
    monkeypatch.setenv('ACG_REVIEW_POLICY_VERSION', 'changed')
    third = tmp_path/'third'; third.mkdir()
    c, db3, _, reviews3, _ = build_host(third, missing=False)
    observe(c, db3); c.oneshot_plan.submit(actions())
    assert len(reviews3) == 2


def test_spec_publication_refreshes_retained_graph_and_only_target_cache(tmp_path):
    a, db, _, _, bundle = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions()); a.oneshot_plan.retain()
    plan = a.oneshot_plan; ctrl = plan.retained_controller
    plan.consequence_cache[json.dumps([ADDRESS, 'old'])] = 1
    other_key = json.dumps(['cancel_pending_order', 'unchanged'])
    plan.consequence_cache[other_key] = 2
    before = copy.deepcopy(a.state_cache)
    changed = copy.deepcopy(bundle)
    changed['spec']['effects']['change']['policies'].append({'id': 'extra', 'expression': {'const': True}})
    a.maintenance.extensions._install(ADDRESS, changed, {})
    assert ctrl.specs_by_tool[ADDRESS]['effects']['change']['policies'][-1]['id'] == 'extra'
    assert plan.consequence_cache == {other_key: 2}
    assert a.state_cache == before
    assert a.adapter.session.engine.incremental_derivation
    assert not a.adapter.session.engine.remaining_budget


def test_partial_binding_preserves_distinct_intents_and_never_guesses(tmp_path):
    from acg.integrations.tau_oneshot_plan import HandoffNotReady
    a, db, _, _, _ = build_host(tmp_path, missing=False)
    observe(a, db)
    payload = actions(); payload['actions'][0]['known_args'] = {}
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit(payload)
    assert a.oneshot_plan.controller is None
    payload['actions'][0]['known_args'] = {'order_id': '#W1'}
    a.oneshot_plan.submit(payload); a.oneshot_plan.retain()
    c = a.oneshot_plan.retained_controller
    a.oneshot_plan.bind_call(call(ADDRESS, full_address(a)))
    assert c.goals['a1'].order_id == '#W1' and c.goals['a1'].status == 'pending'
    a.oneshot_plan.bind_call(call(ADDRESS, full_address(a)), completed=True)
    assert c.goals['a1'].status == 'completed'
    # Unknown new targets must not become ambiguous placeholder nodes, and a
    # failed handoff must preserve completed work and the unmentioned item goal.
    before = copy.deepcopy(c.goals)
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit({'actions': [{'tool': ADDRESS, 'known_args': {}},
                                          {'tool': ADDRESS, 'known_args': {}}]})
    assert c.goals == before and len(c.goals) == 2
    generate_oneshot(a, lambda m,s: AssistantMessage.text('Understood'),
        UserMessage(role='user', content='Cancel that request.'), SimpleNamespace(messages=[]))
    assert a.oneshot_plan.retained_controller is c


def test_cache_changed_mapping_misses_and_rejection_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv('ACG_REVIEW_CACHE_DIR', str(tmp_path))
    cache = ReviewCache(); payload = {'spec': {}, 'mapping': {'x': '$.x'}}
    cache.put(payload, {'accepted': True, 'findings': []})
    assert ReviewCache().get(payload)['accepted']
    assert ReviewCache().get({'spec': {}, 'mapping': {'x': '$.y'}}) is None
    bad = {'spec': {'bad': True}}
    cache.put(bad, {'accepted': False, 'findings': ['invalid']})
    assert ReviewCache().get(bad) is None


def test_real_message_flow_build_read_confirm_execute(monkeypatch, tmp_path):
    from tau2.agent.llm_agent import LLMAgent
    a, db, builds, _, _ = build_host(tmp_path)
    state = a.get_init_state()
    observe(a, db, orders=False)
    # The generated address specification intentionally has no transition
    # model. Use an independent second order for this execution-flow test;
    # the overlapping unknown-impact case is explicitly blocked below.
    a.observed_order_ids.add('#W2')
    payload = actions()
    payload['actions'][1] = {'tool': 'cancel_pending_order',
                            'known_args': {'order_id': '#W2', 'reason': 'ordered by mistake'}}
    actor_calls = []
    def actor(self, message, state):
        state.messages.append(message)
        actor_calls.append(message)
        if len(actor_calls) == 1:
            return AssistantMessage.text(None, tool_calls=[call('analyze_actions', payload, 'plan')])
        c = a.oneshot_plan.controller or a.oneshot_plan.retained_controller
        if c.goals['a1'].status == 'pending':
            return AssistantMessage.text(None, tool_calls=[call(ADDRESS, full_address(a), 'write')])
        return AssistantMessage.text('Address changed and other order cancelled.')
    monkeypatch.setattr(LLMAgent, '_generate_next_message', actor)
    reply, state = a.generate_next_message(UserMessage(role='user',
        content='Change the first order address and cancel the other order.'), state)
    writes = []
    for _ in range(10):
        if reply.tool_calls:
            native = reply.tool_calls[0]
            if native.name in a.mutating_tool_names: writes.append(native.name)
            result = next(t for t in a.tools if t.name == native.name)(**native.arguments)
            result = result.model_dump(mode='json') if hasattr(result, 'model_dump') else result
            reply, state = a.generate_next_message(ToolMessage(role='tool', id=native.id,
                content=result if isinstance(result, str) else json.dumps(result), error=False), state)
        elif 'TRUSTED ACTION CONFIRMATION' in (reply.content or ''):
            reply, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
        else:
            break
    assert reply.content == 'Address changed and other order cancelled.'
    assert sorted(writes) == sorted([ADDRESS, 'cancel_pending_order'])
    assert len(builds) == 2
    assert all(g.status == 'completed' for g in a.oneshot_plan.retained_controller.goals.values())
    assert a.state_cache['orders']['#W1']['address']['address1'] == 'B'
    assert a.state_cache['orders']['#W2']['status'] == 'cancelled'
    assert a.adapter.session.engine.incremental_derivation
    assert all(atom in a.adapter.session.engine.topo_rank for atom in a.adapter.session.engine.rules_by_output)


def test_incremental_migration_reindexes_new_rules_and_preserves_other_approval():
    from test_migration import active_engine
    from migration import migrate
    from acg.core import EffectRequest
    old = active_engine(); old.incremental_derivation = True
    reservation = old.prepare(EffectRequest('purchase', {'resource': 'R0'}))
    assert reservation.reservation_id
    spec = copy.deepcopy(old.spec)
    spec['derivations'].insert(0, {'id': 'base_copy', 'output': 'copied',
        'expression': {'atom': 'base'}, 'authority': 'inherit'})
    spec['derivations'][1]['expression']['args'][0] = {'atom': 'copied'}
    new, audit = migrate(old, spec)
    assert new.incremental_derivation and 'copied' in new.topo_rank
    assert new.bindings['total'].value == old.bindings['total'].value
    assert not new.bindings['approval'].authorized
    assert new.bindings['independent'] == old.bindings['independent']
    assert reservation.reservation_id not in new.reservations
    assert new.prepare(EffectRequest('purchase', {'resource': 'R0'})).decision == 'ask'
    new.ingest_event({'event_type': 'revision', 'fields': {'base': 50}, 'evidence_ids': ['new']})
    assert new.bindings['total'].value == 57
    assert new.bindings['independent'] == old.bindings['independent']


def test_new_rule_cancels_confirmation_before_commit(tmp_path):
    from acg.adapter import NativeCandidateEnvelope
    a, db, _, _, bundle = build_host(tmp_path)
    observe(a, db); a.oneshot_plan.submit(actions())
    a.maintenance.observe_tool(SimpleNamespace(name='get_order_details', arguments={'order_id': '#W1'}),
                              db['orders']['#W1'], 'r')
    native = a._native_candidate(call(ADDRESS, full_address(a)), 0)
    ask = a.adapter.handle_candidate(NativeCandidateEnvelope(b'write', (native,)))
    assert ask.decision == 'ask_confirmation'
    changed = copy.deepcopy(bundle)
    changed['spec']['effects']['change']['policies'].append({'id': 'new_restriction', 'expression': {'const': False}})
    a.maintenance.extensions._install(ADDRESS, changed, {})
    assert a.adapter.pending is None
    attempted = a.adapter.handle_confirmation(proposal_id=ask.proposal_id, user_text='CONFIRM',
                                              latest_visible_disclosure=ask.disclosure)
    assert attempted.decision != 'replay'
    assert not a.committed_receipts


def test_incremental_session_propagates_confirmed_parent_to_inherited_proof():
    from acg.session import AuthorizationSession
    from acg.serialization import SerializationCandidate
    from acg.core import EffectRequest
    spec = {'authorization_scope': {'namespace': 'x', 'arguments': ['x']},
        'derivations': [{'id':'first', 'output':'p', 'expression':{'atom':'x'}, 'authority':'confirm'},
                        {'id':'second', 'output':'q', 'expression':{'atom':'p'}, 'authority':'inherit'}],
        'effects': {'write': {'argument_bindings': {'x':'x'}, 'proof_atoms':['q'], 'budget':1}}}
    session = AuthorizationSession(); session.engine.incremental_derivation = True
    candidate = SerializationCandidate(candidate_id='x', request=EffectRequest('write', {'x':1}),
        effect_spec=spec, predicted_transition=None, original_index=0)
    ctx = session.install(candidate)
    session.grant(ctx, ({'event_type':'commitment', 'fields':{'x':1}, 'evidence_ids':['user']},
                       {'event_type':'confirm_derived', 'atom_id':'p', 'evidence_id':'user'}), renew=True)
    assert session.engine.bindings[ctx.atoms['q']].authorized
    assert session.engine.prepare(ctx.request()).decision == 'authorize'
    changed = copy.deepcopy(spec)
    changed['derivations'] = [{'id':'new', 'output':'q', 'expression':{'atom':'x'}, 'authority':'inherit'}]
    candidate2 = SerializationCandidate(candidate_id='y', request=EffectRequest('write', {'x':1}),
        effect_spec=changed, predicted_transition=None, original_index=0)
    ctx2 = session.install(candidate2)
    assert session.engine.bindings[ctx2.atoms['q']].active


def test_only_identical_complete_actions_or_templates_are_deduplicated(tmp_path):
    a, db, _, _, _ = build_host(tmp_path, missing=False)
    observe(a, db)
    address = {'tool': ADDRESS, 'known_args': full_address(a)}
    other = copy.deepcopy(address); other['known_args']['address1'] = 'C'
    a.oneshot_plan.submit({'actions': [address, copy.deepcopy(address), other]})
    assert len(a.oneshot_plan.controller.goals) == 2
    assert {g.known_arguments['address1'] for g in a.oneshot_plan.controller.goals.values()} == {'B', 'C'}


def test_generated_write_without_host_state_mapping_requires_fresh_native_reads(tmp_path):
    a, db, _, _, _ = build_host(tmp_path)
    a.native_state_patch_contracts.pop(ADDRESS)
    observe(a, db); a.oneshot_plan.submit(actions())
    state = a.get_init_state()
    a.native_state_patch_contracts.pop(ADDRESS)
    observe(a, db); a.oneshot_plan.submit(actions())
    write = call(ADDRESS, full_address(a))
    state.messages.append(AssistantMessage.text(None, tool_calls=[write]))
    a._observe_one_tool(ToolMessage(role='tool', id=write.id,
        content=json.dumps(db['orders']['#W1']), error=False), state)
    assert not a.observed_order_ids and not a.observed_user_ids
    assert not a.global_witness_fields

def test_generated_missing_evidence_overrides_host_observed_marker(tmp_path):
    a, db, _, _, _ = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    ext = a.maintenance.extensions
    ext.observe_tool(SimpleNamespace(name='get_order_details', arguments={'order_id': '#W1'}),
                     db['orders']['#W1'], 'read-before')
    # Existing conservative write invalidation is authoritative for generated witnesses.
    ext.observe_tool(SimpleNamespace(name=ADDRESS, arguments=full_address(a)), {}, 'write')
    assert '#W1' in a.observed_order_ids
    advice, read = a.oneshot_plan.analyze()
    assert advice['missing']['a1']
    assert read is not None and read.tool_name == 'get_order_details'
    assert read.arguments == {'order_id': '#W1'}
    # No unbounded repeated read in the absence of a result.
    _, repeated = a.oneshot_plan.analyze()
    assert repeated is None
    ext.observe_tool(SimpleNamespace(name=read.tool_name, arguments=read.arguments),
                     db['orders']['#W1'], 'read-after')
    advice, _ = a.oneshot_plan.analyze()
    assert not advice['missing']['a1']
    assert not a.adapter.session.engine.remaining_budget


def test_spec_update_reopens_read_repair_without_dropping_state(tmp_path):
    a, db, _, _, bundle = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    plan = a.oneshot_plan
    plan.analyze()
    c = plan.controller
    plan.tried_reads.add(json.dumps(['get_order_details', {'order_id': '#W1'}], sort_keys=True))
    goals = dict(c.goals)
    state = copy.deepcopy(a.state_cache)
    changed = copy.deepcopy(bundle)
    changed['spec']['effects']['change']['policies'].append({'id': 'extra', 'expression': {'const': True}})
    a.maintenance.extensions._install(ADDRESS, changed, {})
    assert c.last_report is None
    assert not plan.tried_reads
    assert all(c.goals[k] is g for k, g in goals.items())
    assert a.state_cache == state
    _, read = plan.analyze()
    assert read is not None and read.tool_name == 'get_order_details'

ITEMS = 'modify_pending_order_items'


def generated_items_bundle(tools, with_transition=True):
    # Scripted construction output tests the integration; it is not evidence of
    # a real model's policy translation accuracy.
    b = address_bundle(tools)
    b['tool_name'] = ITEMS
    b['witnesses'].pop('old_address')
    params = next(t for t in tools if t.name == ITEMS).openai_schema['function']['parameters']['required']
    b['spec']['execution_metadata']['required_witnesses'].remove('old_address')
    b['spec']['derivations'][0]['expression']['fields'] = {p: {'atom': p} for p in params}
    b['spec']['effects']['change']['argument_bindings'] = {p: p for p in params}
    if with_transition:
        b['predicted_transition'] = {'collection': 'orders', 'key_argument': 'order_id',
            'field_updates': {'status': {'const': 'pending (item modified)'}}}
    return b


@pytest.mark.parametrize('with_transition', [True, False])
def test_missing_items_build_then_same_order_sequence(monkeypatch, tmp_path, with_transition):
    from tau2.agent.llm_agent import LLMAgent
    from test_oneshot_flow_fixes import _full_address, _full_items
    a, db, builds, reviews, _ = build_host(tmp_path, missing_tool=ITEMS,
        generated_bundle=lambda tools: generated_items_bundle(tools, with_transition))
    state = a.get_init_state()
    observe(a, db)
    before = copy.deepcopy(db)
    payload = {'actions': [{'tool': ITEMS, 'known_args': _full_items()},
                           {'tool': ADDRESS, 'known_args': _full_address()}]}
    model_calls = []
    def actor(self, message, state):
        model_calls.append(message); state.messages.append(message)
        if len(model_calls) == 1:
            return AssistantMessage.text(None, tool_calls=[call('analyze_actions', payload, 'plan')])
        return AssistantMessage.text('Finished' if with_transition else 'Impact unknown; cannot proceed.')
    monkeypatch.setattr(LLMAgent, '_generate_next_message', actor)
    reply, state = a.generate_next_message(UserMessage(role='user', content='Change address and items on my order.'), state)
    writes = []
    report = (a.oneshot_plan.controller or a.oneshot_plan.retained_controller).last_report
    if not with_transition:
        assert report.uncertainty_holds
        assert not a.adapter.pending
        assert a.state_cache == before
        assert not a.oneshot_plan.execution_results
        return
    assert ('a2', 'a1') in report.hard_precedence_edges
    for _ in range(14):
        if reply.tool_calls:
            native = reply.tool_calls[0]
            if native.name in a.mutating_tool_names: writes.append(native.name)
            result = next(t for t in a.tools if t.name == native.name)(**native.arguments)
            result = result.model_dump(mode='json') if hasattr(result, 'model_dump') else result
            reply, state = a.generate_next_message(ToolMessage(role='tool', id=native.id,
                content=result if isinstance(result, str) else json.dumps(result), error=False), state)
        elif 'TRUSTED ACTION CONFIRMATION' in (reply.content or ''):
            reply, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
        else: break
    assert writes == [ADDRESS, ITEMS]
    assert reply.content == 'Finished'
    assert len(builds) == 2 and reviews
    assert a.state_cache['orders']['#W1']['status'] == 'pending (item modified)'
    assert all(g.status == 'completed' for g in a.oneshot_plan.retained_controller.goals.values())


def test_generated_witness_counterfactual_reprojects_without_mutating_live_facts(tmp_path):
    a, db, _, _, _ = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    ext = a.maintenance.extensions
    ext.observe_tool(SimpleNamespace(name='get_order_details', arguments={'order_id': '#W1'}), db['orders']['#W1'], 'real')
    c = a.oneshot_plan.controller
    ob = next(o for o in c._build_planner_obligations()[0] if o.obligation_id == 'a1')
    snapshot = c._observed_snapshot(); simulated = copy.deepcopy(snapshot)
    simulated['orders']['#W1']['status'] = 'pending (item modified)'
    saved = copy.deepcopy(ext.observations)
    fields = c._project_witnesses(ob.options[0], simulated)
    assert fields['status'] == 'pending (item modified)'
    assert ext.observations == saved
    assert c._observed_snapshot() == snapshot

def test_transition_validation_and_citations_are_required(tmp_path):
    from acg.executable_spec import validate_bundle, manifest_entry
    from domain_lambda import ExecutableRevision
    a, _, _, _, b = build_host(tmp_path)
    ext = a.maintenance.extensions
    t = {'collection': 'orders', 'key_argument': 'order_id', 'field_updates': {'status': {'const': 'pending'}}}
    b['predicted_transition'] = t
    assert validate_bundle(b, ext.catalog)['accepted']
    assert manifest_entry(b)['predicted_transition'] == t
    b['predicted_transition']['key_argument'] = 'invented_parameter'
    assert not validate_bundle(b, ext.catalog)['accepted']
    b['predicted_transition'] = t = copy.deepcopy(t)
    b['predicted_transition']['key_argument'] = 'order_id'
    rev = ExecutableRevision(None, ext._sources() if hasattr(ext, '_sources') else {'policy': 'policy'}, {},
        ext.catalog, ADDRESS, lambda _: {'accepted': True, 'findings': [], 'covered_sources': ['policy']})
    links = {k: ['policy'] for k in bundle_entries(b) if not k.startswith('transition:')}
    result = rev.review(b, links)
    assert result['accepted'] is False
