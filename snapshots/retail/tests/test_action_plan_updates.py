"""Zero-API regressions for persistent, per-action edits and native mediation."""
import copy
import json

import pytest
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

from acg.integrations.tau_oneshot_plan import generate_oneshot
from test_oneshot_flow_fixes import (
    _make_real_tool_agent, _full_address, _full_items, _call, _exec_tool, _read_audit,
)


ADDRESS = 'modify_pending_order_address'
ITEMS = 'modify_pending_order_items'


def host(tmp_path, mode='oneshot'):
    a, db = _make_real_tool_agent(tmp_path, mode)
    state = a.get_init_state()
    a.state_cache = copy.deepcopy(db)
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = {'#W1', '#W2'}
    a.observed_product_ids = {'p1'}
    return a, state


def row(tool, args, **extra):
    return dict(tool=tool, known_args=args, **extra)


def initial(a, partial=False):
    a.oneshot_plan.submit({'actions': [
        row(ADDRESS, {'order_id': '#W1'} if partial else _full_address()),
        row(ITEMS, _full_items()),
    ]})
    a.oneshot_plan.analyze()
    a.oneshot_plan.retain()
    return a.oneshot_plan.retained_controller


def scripted(monkeypatch, replies):
    replies = iter(replies)
    calls = []
    def model(self, message, state):
        calls.append(message)
        state.messages.append(message)
        return next(replies)
    monkeypatch.setattr(LLMAgent, '_generate_next_message', model)
    return calls


def test_fill_and_change_parameters_keep_nodes_planner_and_untouched_branch(tmp_path):
    a, _ = host(tmp_path)
    c = initial(a, partial=True)
    plan = a.oneshot_plan
    graph = c.planner
    first, second = c.goals['a1'], c.goals['a2']
    plan.submit({'actions': [row(ADDRESS, _full_address())]})
    plan.analyze()
    assert plan.controller is c and c.planner is graph
    assert c.goals['a1'] is first and c.goals['a2'] is second
    assert set(c.goals) == {'a1', 'a2'}
    assert ('a1', 'a2') in c.last_report.hard_precedence_edges
    plan.retain()
    plan.submit({'actions': [row(ADDRESS, {'order_id': '#W1', 'address1': 'Replacement'})]})
    assert first.known_arguments['address1'] == 'Replacement'
    assert first.known_arguments['city'] == _full_address()['city']
    assert second.known_arguments == _full_items()


def test_partial_and_total_revocation_are_the_same_operation_and_keep_history(tmp_path):
    a, _ = host(tmp_path)
    c = initial(a)
    p = a.oneshot_plan
    p.submit({'actions': [row(ADDRESS, _full_address('#W2'), operation='add')]})
    third = c.goals['a3']
    graph = c.planner
    p.submit({'actions': [row(ADDRESS, {}, action_id='a1', operation='cancel'),
                          row(ITEMS, {}, action_id='a2', operation='cancel')]})
    p.analyze()
    assert c.goals['a1'].status == c.goals['a2'].status == 'cancelled_by_user'
    assert c.goals['a3'] is third and third.status == 'pending'
    assert c.last_report.ordering_unblocked_frontier == ('a3',)
    p.submit({'actions': [row(ADDRESS, {}, action_id='a3', operation='cancel')]})
    p.analyze()
    assert p.controller is c and c.planner is graph
    assert set(c.goals) == {'a1', 'a2', 'a3'}
    assert not c.last_report.ordering_unblocked_frontier
    assert all(g.status == 'cancelled_by_user' for g in c.goals.values())
    p.submit({'actions': [row(ADDRESS, _full_address(), operation='add')]})
    assert c.goals['a4'].status == 'pending'
    assert all(c.goals[k].status == 'cancelled_by_user' for k in ['a1', 'a2', 'a3'])


def test_user_message_keeps_plan_and_uses_only_normal_model_turn(tmp_path):
    a, state = host(tmp_path)
    c = initial(a, partial=True)
    calls = []
    def ordinary(message, state):
        calls.append(message)
        state.messages.append(message)
        return AssistantMessage.text('Please include the postcode.')
    generate_oneshot(a, ordinary, UserMessage(role='user', content='Use the Boston address.'), state)
    assert len(calls) == 1
    assert a.oneshot_plan.retained_controller is c
    assert c.goals['a1'].status == c.goals['a2'].status == 'pending'
    # Prose alone cannot silently cancel an action either.
    generate_oneshot(a, ordinary, UserMessage(role='user', content='Do not exchange the items.'), state)
    assert c.goals['a2'].status == 'pending'


def test_parameter_reply_native_call_binds_existing_node_and_advances_next(monkeypatch, tmp_path):
    a, state = host(tmp_path)
    c = initial(a, partial=True)
    calls = scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[
        _call(ADDRESS, _full_address(), 'filled_address')])])
    ask, state = a.generate_next_message(UserMessage(role='user', content='Use 99 New Ave, Boston MA 02101, USA.'), state)
    assert ADDRESS in ask.content and 'TRUSTED ACTION CONFIRMATION' in ask.content
    assert a.oneshot_plan.retained_controller is c
    write, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    next_ask, state = a.generate_next_message(ToolMessage(role='tool', id=write.tool_calls[0].id,
        content=_exec_tool(a, write.tool_calls[0]), error=False), state)
    assert ITEMS in next_ask.content and 'TRUSTED ACTION CONFIRMATION' in next_ask.content
    assert len(calls) == 1
    assert c.goals['a1'].status == 'completed' and c.goals['a2'].status == 'pending'


def test_changed_parameters_invalidate_old_disclosure_only_and_keep_budget(tmp_path):
    from acg.adapter import NativeCandidateEnvelope
    a, _ = host(tmp_path)
    c = initial(a)
    old = a._native_candidate(_call(ADDRESS, _full_address(), 'old'), 0)
    ask = a.adapter.handle_candidate(NativeCandidateEnvelope(b'old', (old,)))
    assert ask.decision == 'ask_confirmation'
    pending = a.adapter.pending
    old_budget = copy.deepcopy(a.adapter.session.engine.remaining_budget)
    a.oneshot_plan.submit({'actions': [row(ADDRESS, {'order_id': '#W1', 'address1': 'New value'})]})
    assert a.adapter.pending is None
    assert a.adapter.session.engine.remaining_budget == old_budget
    out = a.adapter.handle_confirmation(proposal_id=pending.proposal_id, user_text='CONFIRM',
                                        latest_visible_disclosure=ask.disclosure)
    assert out.decision == 'block'
    new_args = dict(c.goals['a1'].known_arguments)
    new = a._native_candidate(_call(ADDRESS, new_args, 'new'), 0)
    new_ask = a.adapter.handle_candidate(NativeCandidateEnvelope(b'new', (new,)))
    assert new_ask.decision == 'ask_confirmation' and 'New value' in new_ask.disclosure


def test_invalid_or_ambiguous_update_never_destroys_current_plan(tmp_path):
    a, _ = host(tmp_path)
    c = initial(a)
    original = copy.deepcopy(c.goals)
    with pytest.raises(Exception):
        a.oneshot_plan.submit({'actions': [row(ADDRESS, {'order_id': '#W1', 'address1': 'Changed'}),
                                           row(ITEMS, {'bad_field': True})]})
    assert c.goals == original
    a.oneshot_plan.submit({'actions': [row(ADDRESS, _full_address(), operation='add')]})
    original = copy.deepcopy(c.goals)
    with pytest.raises(ValueError, match='Ambiguous'):
        a.oneshot_plan.submit({'actions': [row(ADDRESS, {'order_id': '#W1', 'address1': 'Unknown target'})]})
    assert c.goals == original
    a.oneshot_plan.submit({'actions': [row(ADDRESS, {'address1': 'Only a3'}, action_id='a3')]})
    assert c.goals['a1'].known_arguments['address1'] != 'Only a3'
    assert c.goals['a3'].known_arguments['address1'] == 'Only a3'


def test_model_fallback_write_cannot_bypass_retained_precedence(monkeypatch, tmp_path):
    a, state = host(tmp_path)
    c = initial(a, partial=True)
    scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[_call(ITEMS, _full_items(), 'wrong')]),
                           AssistantMessage.text('What is the new address?')])
    reply, state = a.generate_next_message(UserMessage(role='user', content='Continue.'), state)
    assert reply.content == 'What is the new address?'
    assert a.adapter.pending is None and not a.executed_by_call_id
    assert c.goals['a1'].status == c.goals['a2'].status == 'pending'
    assert any(e.get('decision') == 'oneshot_order_redirect' for e in _read_audit(a))


def test_model_read_receipt_returns_to_graph_without_extra_generation(monkeypatch, tmp_path):
    a, state = host(tmp_path, mode='oneshot_ordering')
    c = initial(a)
    a.observed_order_ids.clear()
    calls = scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[
        _call('get_order_details', {'order_id': '#W1'}, 'model_read')])])
    read, state = a.generate_next_message(UserMessage(role='user', content='Check the order first.'), state)
    ask, state = a.generate_next_message(ToolMessage(role='tool', id=read.tool_calls[0].id,
        content=_exec_tool(a, read.tool_calls[0]), error=False), state)
    assert 'TRUSTED ACTION CONFIRMATION' in ask.content and ADDRESS in ask.content
    assert len(calls) == 1
    assert a.oneshot_plan.retained_controller is c
    assert not [e for e in _read_audit(a) if e.get('decision') == 'oneshot_shared_read']


def test_collection_cancellation_never_recreates_children(tmp_path):
    a, _ = host(tmp_path)
    p = a.oneshot_plan
    p.submit({'actions': [row('cancel_pending_order', {'reason': 'ordered by mistake'},
                               scope='all_pending_orders')]})
    p.analyze()
    c = p.controller
    child = c.goals['a1:#W1']
    p.submit({'actions': [row('cancel_pending_order', {}, action_id='a1:#W1', operation='cancel')]})
    p.analyze()
    assert c.goals['a1:#W1'] is child and child.status == 'cancelled_by_user'
    p.submit({'actions': [row('cancel_pending_order', {}, action_id='a1', operation='cancel')]})
    p.analyze()
    assert all(g.status == 'cancelled_by_user' for g in c.goals.values())


def test_completed_action_is_history_and_new_request_gets_a_new_id(tmp_path):
    a, _ = host(tmp_path)
    c = initial(a)
    c.goals['a1'].status = 'completed'
    with pytest.raises(ValueError, match='history'):
        a.oneshot_plan.submit({'actions': [row(ADDRESS, {'address1': 'Changed'}, action_id='a1')]})
    a.oneshot_plan.submit({'actions': [row(ADDRESS, _full_address(), operation='add')]})
    assert c.goals['a1'].status == 'completed'
    assert c.goals['a3'].status == 'pending'


def test_generated_unknown_transition_is_not_bypassed_by_model_candidate(tmp_path):
    from test_unified_retail import build_host, full_address
    from test_tau_oneshot_plan import observe, actions
    a, db, _, _, _ = build_host(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    a.oneshot_plan.analyze()
    a.oneshot_plan.retain()
    conflict = a.oneshot_plan.before_write([_call(ADDRESS, full_address(a), 'model_write')])
    assert conflict is not None
    c = a.oneshot_plan.controller
    assert c.last_report.uncertainty_holds
    assert a.adapter.pending is None


def test_user_updates_address_and_cancels_other_action_in_one_normal_turn(monkeypatch, tmp_path):
    a, state = host(tmp_path)
    c = initial(a, partial=True)
    delta = {'actions': [row(ADDRESS, _full_address()),
                         row(ITEMS, {'order_id': '#W1'}, operation='cancel')]}
    calls = scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[
        _call('analyze_actions', delta, 'edit')]), AssistantMessage.text('Address updated; items unchanged.')])
    ask, state = a.generate_next_message(UserMessage(role='user',
        content='Use 99 New Ave, Boston MA 02101 USA; do not change the items.'), state)
    assert ADDRESS in ask.content and 'TRUSTED ACTION CONFIRMATION' in ask.content
    assert c.goals['a2'].status == 'cancelled_by_user'
    write, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    done, state = a.generate_next_message(ToolMessage(role='tool', id=write.tool_calls[0].id,
        content=_exec_tool(a, write.tool_calls[0]), error=False), state)
    assert done.content == 'Address updated; items unchanged.' and len(calls) == 2
    receipt = a.oneshot_plan.execution_results[write.tool_calls[0].id]
    assert receipt['error'] is False and receipt['action_id'] == 'a1'
    assert receipt['result']['address']['address1'] == '99 New Ave'
    assert c.goals['a1'].status == 'completed' and c.goals['a2'].status == 'cancelled_by_user'
    assert a.state_cache['orders']['#W1']['status'] == 'pending'


def test_change_does_not_revoke_an_unrelated_unconsumed_approval(tmp_path):
    from acg.adapter import NativeCandidateEnvelope
    a, _ = host(tmp_path)
    initial(a)
    session = a.adapter.session
    contexts = []
    for oid in ['#W1', '#W2']:
        native = a._native_candidate(_call(ADDRESS, _full_address(oid), oid), 0)
        ask = a.adapter.handle_candidate(NativeCandidateEnvelope(oid.encode(), (native,)))
        pending = a.adapter.pending
        granted = a.adapter.mediator.respond(proposal_id=pending.proposal_id,
            user_text='CONFIRM', latest_visible_disclosure=ask.disclosure)
        assert granted.decision == 'authorize'
        session.grant(pending.context, granted.events, renew=True)
        contexts.append(pending.context)
        a.adapter._clear_pending()
    second = contexts[1]
    old_lease = copy.deepcopy(session.engine.bindings[second.lease])
    old_budget = copy.deepcopy(session.engine.remaining_budget)
    a.oneshot_plan.submit({'actions': [row(ADDRESS, {'order_id': '#W1', 'address1': 'New address'})]})
    assert session.engine.bindings[second.lease] == old_lease
    assert session.engine.remaining_budget == old_budget
    withdrawn = session.engine.prepare(contexts[0].request())
    assert withdrawn.decision == 'ask' and withdrawn.reservation_id is None
    allowed = session.engine.prepare(second.request())
    assert allowed.decision == 'authorize'
    session.engine.abort(allowed.reservation_id)


def test_dispatched_action_cannot_be_rewritten_while_waiting_for_receipt(monkeypatch, tmp_path):
    a, state = host(tmp_path)
    c = initial(a)
    scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[
        _call(ADDRESS, _full_address(), 'native_address')])])
    _, state = a.generate_next_message(UserMessage(role='user', content='Proceed with the address.'), state)
    write, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert write.tool_calls[0].id in a.executed_by_call_id
    with pytest.raises(ValueError, match='dispatched'):
        a.oneshot_plan.submit({'actions': [row(ADDRESS, {}, action_id='a1', operation='cancel')]})
    assert c.goals['a1'].status == 'pending'


def test_cancellation_is_idempotent_and_cannot_erase_completed_history(tmp_path):
    a, _ = host(tmp_path)
    c = initial(a)
    c.goals['a1'].status = 'completed'
    delta = {'actions': [row(ADDRESS, {}, action_id='a1', operation='cancel'),
                         row(ITEMS, {}, action_id='a2', operation='cancel')]}
    a.oneshot_plan.submit(delta)
    first = copy.deepcopy(c.goals)
    a.oneshot_plan.submit(delta)
    assert c.goals == first
    assert c.goals['a1'].status == 'completed'
    assert c.goals['a2'].status == 'cancelled_by_user'

def test_failed_receipt_ends_attempt_without_completing_goal(monkeypatch, tmp_path):
    a, state = host(tmp_path)
    c = initial(a)
    scripted(monkeypatch, [AssistantMessage.text(None, tool_calls=[
        _call(ADDRESS, _full_address(), 'failed_address')]), AssistantMessage.text('Operation failed.')])
    _, state = a.generate_next_message(UserMessage(role='user', content='Proceed.'), state)
    write, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    call = write.tool_calls[0]
    budget = copy.deepcopy(a.adapter.session.engine.remaining_budget)
    _, state = a.generate_next_message(ToolMessage(role='tool', id=call.id,
        content='Execution outcome uncertain', error=True), state)
    assert call.id not in a.executed_by_call_id
    assert a.oneshot_plan.execution_results[call.id]['error'] is True
    assert a.oneshot_plan.execution_results[call.id]['result'] == 'Execution outcome uncertain'
    assert c.goals['a1'].status == 'pending'
    assert '#W1' not in a.observed_order_ids
    assert a.adapter.session.engine.remaining_budget == budget
    a.oneshot_plan.submit({'actions': [row(ADDRESS, {}, action_id='a1', operation='cancel')]})
    assert c.goals['a1'].status == 'cancelled_by_user'

@pytest.mark.parametrize('tool,args,result', [
    ('modify_pending_order_address', {'order_id': '#W1'}, {'address': {'city': 'Boston'}}),
    ('cancel_pending_order', {'order_id': '#W1'}, {'status': 'cancelled'}),
    ('return_delivered_order_items', {'order_id': '#W2'}, {'return_items': ['i1']}),
])
@pytest.mark.parametrize('error', [False, True])
def test_native_results_survive_plan_detach_without_reinterpretation(tmp_path, tool, args, result, error):
    a, _ = host(tmp_path)
    plan = a.oneshot_plan
    call = _call(tool, args, 'receipt1')
    plan.advanced_call_to_goal[call.id] = 'a1'
    result = copy.deepcopy(result)
    plan.record_result(call, result, error=error)
    saved = copy.deepcopy(plan.execution_results)
    result.clear()
    plan.clear()
    plan.record_result(call, {'duplicate': True}, error=not error)
    assert plan.execution_results == saved
    assert saved['receipt1']['action_id'] == 'a1'
    assert saved['receipt1']['error'] == error
    assert saved['receipt1']['result']
