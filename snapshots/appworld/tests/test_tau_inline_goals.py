import json

import pytest
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.utils.llm_utils import to_litellm_messages

from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tau_inline_goals import inline_tool_schemas
from acg.integrations.tau_inline_goals import normalize_source_quote
from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools


def make_agent(tmp_path, mode='incremental'):
    path = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    return TauRetailACGAgent(tools=tools, domain_policy=policy, llm='stub', llm_args={},
        db_path=path, audit_path=tmp_path/'audit.jsonl', graph_mode=mode)


def delta(turn=1, **changes):
    return dict(through_turn=turn, add=[], confirm_needed=[], mark_not_needed=[], mark_cancelled=[], **{}) | changes


def tagged(d, text=''):
    return '<acg_goals>' + json.dumps(d) + '</acg_goals>' + text


def goals():
    return [dict(tool='modify_pending_order_address', scope_mode='all_pending_orders', conditional=False),
            dict(tool='modify_pending_order_items', scope_mode='explicit', order_id='W1', conditional=False)]


def test_quote_typography_is_not_a_semantic_change():
    assert normalize_source_quote("that's the only pending small t-shirt") in normalize_source_quote("And that\u2019s the only pending small t-shirt, so that covers all of them.")
    assert normalize_source_quote("It's the only pending small t-shirt") in normalize_source_quote("It\u2019s the only pending small t-shirt\u2014apply the change.")
    assert normalize_source_quote('cancel W2') not in normalize_source_quote('cancel W1')
    assert normalize_source_quote('Do cancel W1') not in normalize_source_quote('Do not cancel W1')


def test_curly_quote_user_evidence_resolves_goal_without_extra_turn(tmp_path):
    c=make_agent(tmp_path).graph_controller
    c.on_user_message('Change my addresses.', '')
    c.consume_inline(AssistantMessage.text(tagged(delta(add=goals()), 'Which address?')))
    gid=next(iter(c.goals))
    c.on_user_message("It\u2019s already correct. No change needed.", '')
    c.consume_inline(AssistantMessage.text(tagged(delta(2,mark_not_needed=[dict(id=gid,source_turn=2,quote="It's already correct. No change needed.")]), 'Understood.')))
    assert c.goals[gid].status=='not_needed'
    assert not c._pending_user_turns and c.inline_errors==0


@pytest.mark.parametrize('mode', ['incremental', 'proactive'])
def test_both_carriers_apply_before_normalization_and_never_call_extractor(tmp_path, monkeypatch, mode):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    controller = agent.graph_controller
    originals = agent.tools
    calls = []
    def generate(**kw):
        calls.append(kw)
        assert '_acg_goals' in kw['tools'][0].openai_schema['function']['parameters']['properties']
        return AssistantMessage.text(None, tool_calls=[ToolCall(id='id1', name='find_user_id_by_email',
            arguments={'email':'yusuf@example.com', '_acg_goals':delta(add=goals())})])
    monkeypatch.setattr('tau2.agent.llm_agent.generate', generate)
    reply, state = agent.generate_next_message(UserMessage(role='user', content='Update my order addresses and swap W1.'),state)
    assert len(calls) == 1
    assert len(controller.goals) == 2
    assert not controller._pending_user_turns
    assert controller.extractor_calls == 0
    assert agent.tools is originals
    assert reply.tool_calls[0].arguments == {'email':'yusuf@example.com'}
    assert all('_acg_goals' not in t.openai_schema['function']['parameters']['properties'] for t in originals)
    to_litellm_messages(state.messages)
    controller.on_user_message('Actually cancel those requests.', '')
    ids = list(controller.goals)
    response = AssistantMessage.text(tagged(delta(2, mark_cancelled=[dict(id=g,source_turn=2,
        quote='cancel those requests') for g in ids]), 'Understood.'))
    controller.consume_inline(response)
    assert response.content == 'Understood.'
    assert all(g.status == 'cancelled_by_user' for g in controller.goals.values())
    assert controller.extractor_calls == 0


@pytest.mark.parametrize('bad', [None, '<acg_goals>{bad}</acg_goals>', tagged(delta(0)), tagged(delta(add=[dict(tool='cancel_pending_order',status='completed')]))])
def test_missing_or_malformed_delta_retains_pending_and_blocks_write(tmp_path, bad):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message('Cancel order W1.', '')
    c.consume_inline(AssistantMessage.text(bad,tool_calls=[ToolCall(id='x',name='cancel_pending_order',arguments={'order_id':'#W1','reason':'no longer needed'})]))
    assert c._pending_user_turns
    assert c.check_before_confirmation([]).action == 'redirect_agent'
    assert not c.goals
    assert c.extractor_calls == 0


def test_new_user_message_prevents_old_graph_auto_dispatch_until_acknowledged(tmp_path):
    c = make_agent(tmp_path,'proactive').graph_controller
    c.on_user_message('Cancel all my pending orders.', '')
    c.consume_inline(AssistantMessage.text(tagged(delta(add=[dict(tool='cancel_pending_order',scope_mode='all_pending_orders')]), 'Which account?')))
    c.on_user_message('Wait, do not cancel anything.', '')
    read, hint = c.before_decision(None)
    assert read is None and 'PENDING_USER_UPDATE' in hint
    assert c.extractor_calls == 0


def test_proactive_reads_use_same_generation_delta_and_preserve_tool_protocol(tmp_path, monkeypatch):
    agent = make_agent(tmp_path,'proactive')
    db = json.loads(_make_stub_retail_db(tmp_path).read_text())
    state = agent.get_init_state()
    calls = []
    def generate(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return AssistantMessage.text(None,tool_calls=[ToolCall(id='identify',name='find_user_id_by_email',
                arguments={'email':'yusuf@example.com','_acg_goals':delta(add=goals())})])
        assert any('ACG_CURRENT_TASK_GRAPH' in (m.content or '') for m in kw['messages'])
        return AssistantMessage.text('What address should I use?')
    monkeypatch.setattr('tau2.agent.llm_agent.generate',generate)
    reply,state=agent.generate_next_message(UserMessage(role='user',content='Update all order addresses and swap W1.'),state)
    reply,state=agent.generate_next_message(ToolMessage(id='identify',role='tool',content='u1',error=False),state)
    read_names=[]
    rounds=0
    while reply.tool_calls:
        rounds += 1
        assert len(reply.tool_calls) == 1  # Strictly respects Retail single-tool-per-turn policy.
        tmsgs = []
        for call in reply.tool_calls:
            read_names.append(call.name)
            result = db['users'][call.arguments['user_id']] if call.name=='get_user_details' else db['orders'][call.arguments['order_id']]
            tmsgs.append(ToolMessage(id=call.id,role='tool',content=json.dumps(result),error=False))
        assert len(calls)==1
        msg = MultiToolMessage(role='tool', tool_messages=tmsgs) if len(tmsgs) > 1 else tmsgs[0]
        reply,state=agent.generate_next_message(msg,state)
    assert rounds == 3  # Policy-compliant single-tool 0-LLM reads: get_user_details, #W1, #W2.
    assert read_names.count('get_user_details')==1
    assert read_names.count('get_order_details')==2
    assert len(calls)==2 and not reply.tool_calls
    assert agent.graph_controller.extractor_calls==0
    to_litellm_messages(state.messages)


def test_identical_parallel_tool_deltas_deduplicated_and_conflicting_rejected(tmp_path):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message('Update all addresses and swap W1.', '')
    d = delta(add=goals())
    # 1. Identical _acg_goals repeated across two parallel tool calls -> accepted cleanly
    msg = AssistantMessage.text(None, tool_calls=[
        ToolCall(id='t1', name='get_order_details', arguments={'order_id': '#W1', '_acg_goals': d}),
        ToolCall(id='t2', name='get_order_details', arguments={'order_id': '#W2', '_acg_goals': d}),
    ])
    c.consume_inline(msg)
    assert c.inline_errors == 0 and len(c.goals) == 2 and not c._pending_user_turns
    assert all('_acg_goals' not in tc.arguments for tc in msg.tool_calls)

    # 2. Conflicting _acg_goals across parallel tool calls -> rejected cleanly & redirect mentions _acg_goals
    c.on_user_message('Actually also cancel W2.', '')
    d2a = delta(2, add=[dict(tool='cancel_pending_order', scope_mode='explicit', order_id='#W2', conditional=False)])
    d2b = delta(2, add=[])
    msg2 = AssistantMessage.text(None, tool_calls=[
        ToolCall(id='t3', name='get_order_details', arguments={'order_id': '#W1', '_acg_goals': d2a}),
        ToolCall(id='t4', name='get_order_details', arguments={'order_id': '#W2', '_acg_goals': d2b}),
    ])
    c.consume_inline(msg2)
    assert c.inline_errors == 1 and c._pending_user_turns
    pre = c.check_before_confirmation([])
    assert pre.action == 'redirect_agent' and '_acg_goals' in (pre.message or '')


def test_fixed_lambda_falsified_goal_superseded_without_premature_drop(tmp_path):
    agent = make_agent(tmp_path, 'proactive')
    db = json.loads(_make_stub_retail_db(tmp_path).read_text())
    c = agent.graph_controller
    agent.presented_user_id = 'u1'
    agent.observed_user_ids.add('u1')
    agent.state_cache.setdefault('users', {})['u1'] = db['users']['u1']
    c.on_tool_observed('get_user_details', {'user_id': 'u1'}, db['users']['u1'], error=False)

    # Model initially guesses exchange_delivered_order_items (unspecified_order) for user saying "exchange item"
    c.on_user_message('Exchange the item in my order.', '')
    c.consume_inline(AssistantMessage.text(tagged(delta(1, add=[
        dict(tool='exchange_delivered_order_items', scope_mode='unspecified_order', order_id=None, conditional=False, note='exchange item')
    ]), 'Checking.')))
    g_guess = next(iter(c.goals.values()))
    assert g_guess.status == 'pending'

    # Observe ONLY #W1 (pending); #W2 is NOT yet observed -> MUST NOT prematurely supersede!
    agent.observed_order_ids.add('#W1')
    agent.state_cache.setdefault('orders', {})['#W1'] = db['orders']['#W1']
    c.on_tool_observed('get_order_details', {'order_id': '#W1'}, db['orders']['#W1'], error=False)
    c.on_user_message('Yes, change #W1.', '')
    c.consume_inline(AssistantMessage.text(tagged(delta(2, add=[
        dict(tool='modify_pending_order_items', scope_mode='explicit', order_id='#W1', conditional=False, note='swap item on #W1')
    ]), 'Got it.')))
    assert g_guess.status == 'pending'  # #W2 still unobserved!

    # Now observe #W2 (also pending) -> ALL user orders observed, ZERO delivered, compatible replacement exists -> superseded!
    agent.observed_order_ids.add('#W2')
    agent.state_cache.setdefault('orders', {})['#W2'] = db['orders']['#W2']
    c.on_tool_observed('get_order_details', {'order_id': '#W2'}, db['orders']['#W2'], error=False)
    assert g_guess.status == 'superseded'
    assert not any(g.goal_id == g_guess.goal_id for g in c.pending_goals())


def test_explicit_order_spec_falsified_and_observed_read_not_re_dispatched(tmp_path):
    agent = make_agent(tmp_path, 'proactive')
    db = json.loads(_make_stub_retail_db(tmp_path).read_text())
    c = agent.graph_controller
    agent.presented_user_id = 'u1'
    agent.observed_user_ids.add('u1')
    agent.observed_order_ids.add('#W1')
    agent.state_cache.setdefault('users', {})['u1'] = db['users']['u1']
    agent.state_cache.setdefault('orders', {})['#W1'] = db['orders']['#W1']
    # Main model already read #W1 -> proactive must NOT dispatch #W1 again!
    c.on_tool_observed('get_order_details', {'order_id': '#W1'}, db['orders']['#W1'], error=False)
    c.on_user_message('Exchange item in #W1.', '')
    c.consume_inline(AssistantMessage.text(tagged(delta(1, add=[
        dict(tool='exchange_delivered_order_items', scope_mode='explicit', order_id='#W1', conditional=False, note='wrong guess on #W1'),
        dict(tool='modify_pending_order_items', scope_mode='explicit', order_id='#W1', conditional=False, note='corrected #W1'),
    ]), 'Checking.')))
    statuses = {g.tool_name: g.status for g in c.goals.values()}
    assert statuses['exchange_delivered_order_items'] == 'superseded'
    assert statuses['modify_pending_order_items'] == 'pending'
    reads, _ = c.before_decision_batch(None)
    assert not any(r.name == 'get_order_details' and r.arguments.get('order_id') == '#W1' for r in reads)


def test_write_same_response_checks_new_goals_before_confirmation(tmp_path, monkeypatch):
    agent=make_agent(tmp_path)
    state=agent.get_init_state()
    checks=[]
    original=agent.graph_controller.check_before_confirmation
    def check(calls):
        checks.append(list(agent.graph_controller.goals.values()))
        return original(calls)
    monkeypatch.setattr(agent.graph_controller,'check_before_confirmation',check)
    responses=[AssistantMessage.text(None,tool_calls=[ToolCall(id='write',name='modify_pending_order_items',arguments={
        'order_id':'#W1','item_ids':['i1'],'new_item_ids':['i1_new'],'payment_method_id':'card_1','_acg_goals':delta(add=goals())})]),AssistantMessage.text('Please provide your email address.')]
    monkeypatch.setattr('tau2.agent.llm_agent.generate',lambda **kw: responses.pop(0))
    reply,state=agent.generate_next_message(UserMessage(role='user',content='Update all addresses and swap W1.'),state)
    assert checks and len(checks[0])==2
    assert agent.graph_controller.extractor_calls==0
    assert not agent.adapter.pending
