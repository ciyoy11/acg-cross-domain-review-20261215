"""Offline checks for plan edits, bound confirmation and maintenance routing."""
import copy
from types import SimpleNamespace

import jsonschema
import pytest
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

from test_action_plan_updates import ADDRESS, ITEMS, host, initial, row, scripted
from test_oneshot_flow_fixes import _call, _exec_tool, _full_address, _full_items, _read_audit
from test_unified_retail import build_host
from test_tau_oneshot_plan import observe, actions


def user(text):
    return UserMessage(role='user', content=text)


def propose(tool=ADDRESS, args=None, cid='write'):
    return AssistantMessage.text(None, tool_calls=[_call(tool, args or _full_address(), cid)])


def test_disclosure_is_bound_but_queue_grants_no_authority(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    c = initial(a)
    scripted(monkeypatch, [propose()])
    ask, s = a.generate_next_message(user('Proceed with both.'), s)
    assert 'step 1 of 2' in ask.content and 'waiting for prerequisites' in ask.content
    assert ask.content == a.adapter.mediator.pending.disclosure
    assert 'plan_summary' not in a.adapter.mediator.pending.payload['fields']
    assert c.goals['a2'].status == 'pending'
    s.messages[-1].content = ask.content.replace('step 1 of 2', 'step 1 of 3')
    denied, s = a.generate_next_message(user('CONFIRM'), s)
    assert not denied.tool_calls and not a.executed_by_call_id and not a.adapter.pending


def test_queue_expanded_children_do_not_count_parent_or_leak_args(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    plan = {'actions': [dict(tool='cancel_pending_order', scope='all_pending_orders',
                             known_args={'reason': 'ordered by mistake'})]}
    scripted(monkeypatch, [propose('analyze_actions', plan)])
    ask, s = a.generate_next_message(user('Cancel both.'), s)
    assert 'step 1 of 2' in ask.content and '#W2 (pending)' in ask.content
    one, s = a.generate_next_message(user('CONFIRM'), s)
    assert len(one.tool_calls) == 1
    call = one.tool_calls[0]
    assert call.arguments['order_id'] == '#W1'
    second, s = a.generate_next_message(ToolMessage(role='tool', id=call.id,
        content=_exec_tool(a, call), error=False), s)
    assert 'step 2 of 2' in second.content and '#W1 (completed)' in second.content
    assert '#W2 (confirm now)' in second.content
    assert not second.tool_calls


def test_open_collection_has_no_fixed_total(tmp_path):
    a, _ = host(tmp_path)
    a.observed_order_ids = {'#W1'}
    p = a.oneshot_plan
    p.submit({'actions': [dict(tool='cancel_pending_order', scope='all_pending_orders',
                              known_args={'reason': 'ordered by mistake'})]})
    p.analyze()
    p.advanced_call_to_goal['current'] = 'a1:#W1'
    text = p.confirmation_summary(SimpleNamespace(candidate_id='current'))
    assert 'scope still open' in text and 'step 1 of' not in text and '#W2' not in text


@pytest.mark.parametrize('reply', ['Where is it going?', 'CONFIRM\nBut change the other item.', 'No.'])
def test_clarification_cannot_approve_and_later_exact_reply_only_refreshes(tmp_path, monkeypatch, reply):
    a, s = host(tmp_path)
    initial(a)
    calls = scripted(monkeypatch, [propose(), AssistantMessage.text(
        'The destination is Boston. Reply CONFIRM to proceed.')])
    first, s = a.generate_next_message(user('Proceed.'), s)
    answer, s = a.generate_next_message(user(reply), s)
    assert 'Boston' in answer.content and 'CONFIRM' not in answer.content
    assert not a.adapter.pending and not a.executed_by_call_id
    renewed, s = a.generate_next_message(user('CONFIRM'), s)
    assert not renewed.tool_calls and 'previous form had expired' in renewed.content
    assert 'proposal-1' in first.content and 'proposal-2' in renewed.content
    assert a.adapter.pending.disclosure == renewed.content and not a.executed_by_call_id
    one, s = a.generate_next_message(user('CONFIRM'), s)
    assert len(one.tool_calls) == 1 and one.tool_calls[0].arguments == _full_address()
    assert len(calls) == 2


def test_orphan_confirmation_cannot_create_a_write(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    scripted(monkeypatch, [])
    reply, s = a.generate_next_message(user('CONFIRM'), s)
    assert not reply.tool_calls and not a.adapter.pending and not a.executed_by_call_id


def test_immediate_model_repeat_held_even_without_analysis(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    scripted(monkeypatch, [propose(), propose(cid='duplicate'), propose(cid='revised',
        args=dict(_full_address(), address1='New street'))])
    first, s = a.generate_next_message(user('Change address.'), s)
    assert 'TRUSTED ACTION CONFIRMATION' in first.content
    reply, s = a.generate_next_message(user('Wait.'), s)
    assert not a.adapter.pending and 'on hold' in reply.content
    next_form, s = a.generate_next_message(user('Use New street instead.'), s)
    assert 'New street' in next_form.content and not next_form.tool_calls


def test_cancel_by_id_is_atomic_and_cannot_revive_expired_action(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    c = initial(a)
    scripted(monkeypatch, [propose(), AssistantMessage.text('I will wait.')])
    _, s = a.generate_next_message(user('Proceed.'), s)
    _, s = a.generate_next_message(user('Hold on.'), s)
    p = a.oneshot_plan
    cancel = {'action_id': 'a1', 'operation': 'cancel'}
    schema = next(t for t in a.tools if t.name == 'analyze_actions').openai_schema['function']['parameters']
    jsonschema.validate({'actions': [cancel]}, schema)
    for invalid in ({'action_id':'missing', 'operation':'cancel'}, dict(cancel, tool=ITEMS),
                    dict(cancel, known_args={'order_id':'#W2'})):
        with pytest.raises(ValueError):
            p.submit({'actions': [dict(cancel, action_id='a2'), invalid]})
        assert all(g.status == 'pending' for g in c.goals.values())
    p.submit({'actions': [cancel]})
    p.submit({'actions': [cancel]})
    assert c.goals['a1'].status == 'cancelled_by_user' and c.goals['a2'].status == 'pending'
    reply, s = a.generate_next_message(user('CONFIRM'), s)
    assert not reply.tool_calls and not a.adapter.pending


def test_duplicate_local_add_reuses_advice_and_invalid_request_preserves_plan(tmp_path, monkeypatch):
    a, s = host(tmp_path)
    payload = {'actions': [row(ADDRESS, {'order_id':'#W1'}, operation='add'),
                           row(ITEMS, _full_items())]}
    requests = scripted(monkeypatch, [propose('analyze_actions', payload, 'x'),
        propose('analyze_actions', payload, 'y'), AssistantMessage.text(None, tool_calls=[
            _call('analyze_actions', {}, 'empty')]), AssistantMessage.text('Please supply the address.')])
    reply, s = a.generate_next_message(user('Update both.'), s)
    p = a.oneshot_plan
    c = p.retained_controller
    assert not reply.tool_calls and len(c.goals) == 2 and p.submission == 1
    assert any(x.get('decision') == 'oneshot_analysis_reused' for x in _read_audit(a))
    assert not any(x.get('decision') == 'oneshot_interface_error' for x in _read_audit(a))
    before = copy.deepcopy(c.goals)
    _, s = a.generate_next_message(user('Continue.'), s)
    assert c.goals == before and p.retained_controller is c
    assert 'known_args' in requests[-1].content and requests[-1].error


def test_normal_denials_skip_both_lambda_paths_and_cached_review_is_visible(tmp_path, monkeypatch):
    monkeypatch.setenv('ACG_REVIEW_CACHE_DIR', str(tmp_path/'shared'))
    for run in range(2):
        target = tmp_path/str(run)
        target.mkdir()
        a, db, builds, reviews, _ = build_host(target, missing=False)
        observe(a, db)
        a.oneshot_plan.submit(actions())
        assert len(reviews) == (2 if run == 0 else 0)
        events = [x for x in _read_audit(a) if x.get('event') == 'lambda_coverage_review']
        assert [x['review']['cache_hit'] for x in events] == [bool(run)] * 2
        m = a.maintenance
        for reason in ['response_not_exact_native_confirm','policy_refuted','candidate_argument_contract_failed']:
            m.after_outcome(SimpleNamespace(decision='block', reason=reason, audit_events=[{'reason':reason}]))
        assert not m.runtime_feedback and not m.extensions.runtime_feedback
        assert not builds
