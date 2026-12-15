"""Zero-API end-to-end tests for one-shot direct ready-action advancement and read-flow fixes."""
import copy
import json
import pytest

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

from acg.integrations.tau_retail import TauRetailACGAgent
from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools


def _make_real_tool_agent(tmp_path, mode='oneshot'):
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = _make_stub_retail_db(tmp_path)
    _, policy = _retail_tools()
    tools = list(RetailTools(RetailDB.model_validate_json(db_path.read_text())).get_tools().values())
    agent = TauRetailACGAgent(
        tools, policy, 'offline', {}, db_path, tmp_path / 'audit.jsonl', graph_mode=mode
    )
    return agent, json.loads(db_path.read_text())


def _call(name, args, cid):
    return ToolCall(id=cid, name=name, arguments=args, requestor='assistant')


def _exec_tool(agent, tc):
    tool = next(t for t in agent.tools if t.name == tc.name)
    res = tool(**tc.arguments)
    payload = res.model_dump(mode='json') if hasattr(res, 'model_dump') else res
    return payload if isinstance(payload, str) else json.dumps(payload)


def _full_address(order_id='#W1'):
    return {
        'order_id': order_id,
        'address1': '99 New Ave',
        'address2': '',
        'city': 'Boston',
        'state': 'MA',
        'country': 'USA',
        'zip': '02101',
    }


def _full_items(order_id='#W1'):
    return {
        'order_id': order_id,
        'item_ids': ['i1'],
        'new_item_ids': ['i1_new'],
        'payment_method_id': 'card_1',
    }


def _read_audit(agent):
    if not agent.audit_path or not agent.audit_path.exists():
        return []
    return [json.loads(line) for line in agent.audit_path.read_text(encoding='utf-8').splitlines() if line.strip()]


@pytest.mark.parametrize('reply_text', ['No, do not confirm yet.', 'Is that the address on my order?'])
def test_unconfirmed_proposal_not_repeated_after_read_but_native_dialogue_can_resume(monkeypatch, tmp_path, reply_text):
    from test_tau_oneshot_plan import observe
    a, db = _make_real_tool_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db)
    payload = {'actions': [
        {'tool': 'modify_pending_order_address', 'known_args': _full_address()},
        {'tool': 'modify_pending_order_items', 'known_args': _full_items()}]}
    scripted = iter([
        AssistantMessage.text(None, tool_calls=[_call('analyze_actions', payload, 'plan1')]),
        AssistantMessage.text(None, tool_calls=[_call('get_order_details', {'order_id': '#W1'}, 'r1')]),
        AssistantMessage.text('Please tell me whether to keep or change that address.'),
        AssistantMessage.text(None, tool_calls=[_call('modify_pending_order_address', _full_address(), 'native1')]),
    ])
    def ordinary(self, message, st):
        st.messages.append(message)
        return next(scripted)
    monkeypatch.setattr(LLMAgent, '_generate_next_message', ordinary)
    proposal, state = a.generate_next_message(UserMessage(role='user', content='Change both.'), state)
    assert 'TRUSTED ACTION CONFIRMATION' in proposal.content
    read, state = a.generate_next_message(UserMessage(role='user', content=reply_text), state)
    assert read.tool_calls[0].name == 'get_order_details'
    result, state = a.generate_next_message(ToolMessage(role='tool', id='r1',
        content=_exec_tool(a, read.tool_calls[0]), error=False), state)
    assert result.content.startswith('Please tell me') and not result.tool_calls
    c = a.oneshot_plan.controller or a.oneshot_plan.retained_controller
    assert len(c.goals) == 2 and all(g.status == 'pending' for g in c.goals.values())
    assert a.adapter.pending is None
    # Dialogue may resolve the question without changing args. Native ACG still
    # requires a new exact confirmation; a graph hold is not goal cancellation.
    next_proposal, state = a.generate_next_message(UserMessage(role='user', content='Keep that address.'), state)
    assert 'TRUSTED ACTION CONFIRMATION' in next_proposal.content
    replay, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert replay.tool_calls[0].name == 'modify_pending_order_address'


def test_unconfirmed_hold_is_per_action_and_exact_parameters(tmp_path):
    from test_tau_oneshot_plan import observe
    a, db = _make_real_tool_agent(tmp_path)
    observe(a, db)
    plan = a.oneshot_plan
    payload = {'actions': [
        {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1')},
        {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W2')}]}
    plan.submit(payload)
    advice, _ = plan.analyze()
    gid, tool, args = plan.select_ready_write_action(advice)
    msg = plan.write_message(gid, tool, args, trigger='test')
    plan.hold_unconfirmed_calls(msg.tool_calls)
    plan.submit(payload)  # unchanged resubmission must not restart the popup
    advice, _ = plan.analyze()
    other = plan.select_ready_write_action(advice)
    assert other is not None and other[0] != gid
    changed = dict(args, address1='100 Different Ave')
    plan.submit({'actions': [{'tool': tool, 'action_id': gid, 'known_args': changed}]})
    advice, _ = plan.analyze()
    ready = plan.select_ready_write_action(dict(advice, frontier=[gid]))
    assert ready == (gid, tool, changed)


def test_independent_missing_parameters_do_not_block_ready_action(tmp_path):
    from test_tau_oneshot_plan import observe
    a, db = _make_real_tool_agent(tmp_path)
    observe(a, db)
    plan = a.oneshot_plan
    plan.submit({'actions': [
        {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1')},
        {'tool': 'modify_pending_order_address', 'known_args': {'order_id': '#W2'}}]})
    advice, _ = plan.analyze()
    ready = plan.select_ready_write_action(advice)
    assert ready is not None and ready[2]['order_id'] == '#W1'


def test_direct_advancement_zero_extra_llm_turns_and_product_read(monkeypatch, tmp_path):
    """Submit [items, address] in reverse order with unobserved order & product.

    Expected:
      - LLM called ONLY TWICE total (1: analyze_actions, 2: final summary).
      - Program auto-reads get_order_details(#W1) and get_product_details(p1), zero duplicates.
      - Program advances modify_pending_order_address first (post_read) straight to native CONFIRM.
      - After address executes, program advances modify_pending_order_items (post_write) straight to CONFIRM.
      - Both actions require native CONFIRM (authorization_granted=False on auto-advance audits).
    """
    a, db = _make_real_tool_agent(tmp_path, mode='oneshot')
    state = a.get_init_state()
    a.state_cache = copy.deepcopy(db)
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = set()
    a.observed_product_ids = set()
    a.observed_item_ids = set()

    plan_payload = {
        'actions': [
            {'tool': 'modify_pending_order_items', 'known_args': _full_items('#W1')},
            {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1')},
        ]
    }
    llm_calls = []
    scripted = iter([
        AssistantMessage.text(None, tool_calls=[_call('analyze_actions', plan_payload, 'plan1')]),
        AssistantMessage.text('Both address and items have been updated.'),
    ])

    def fake_llm(self, message, st):
        llm_calls.append(message)
        st.messages.append(message)
        return next(scripted)

    monkeypatch.setattr(LLMAgent, '_generate_next_message', fake_llm)

    # Turn 1: User request -> LLM calls analyze_actions -> program auto-reads order #W1
    m1, state = a.generate_next_message(
        UserMessage(role='user', content='Change my items and address on #W1.'), state
    )
    assert len(m1.tool_calls) == 1 and m1.tool_calls[0].name == 'get_order_details'
    assert m1.tool_calls[0].arguments == {'order_id': '#W1'}
    assert len(llm_calls) == 1

    # Turn 2: Order result -> program auto-reads product p1 (0 LLM call)
    m2, state = a.generate_next_message(
        ToolMessage(role='tool', id=m1.tool_calls[0].id, content=_exec_tool(a, m1.tool_calls[0]), error=False),
        state,
    )
    assert len(m2.tool_calls) == 1 and m2.tool_calls[0].name == 'get_product_details'
    assert m2.tool_calls[0].arguments == {'product_id': 'p1'}
    assert len(llm_calls) == 1

    # Turn 3: Product result -> program directly advances address (ordering!) straight to CONFIRM (0 LLM call)
    m3, state = a.generate_next_message(
        ToolMessage(role='tool', id=m2.tool_calls[0].id, content=_exec_tool(a, m2.tool_calls[0]), error=False),
        state,
    )
    assert m3.tool_calls is None
    assert 'TRUSTED ACTION CONFIRMATION' in m3.content
    assert 'modify_pending_order_address' in m3.content
    assert len(llm_calls) == 1

    # Turn 4: User CONFIRMs address -> native replay executes address
    m4, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert len(m4.tool_calls) == 1 and m4.tool_calls[0].name == 'modify_pending_order_address'
    assert len(llm_calls) == 1

    # Turn 5: Address result -> program directly advances items (post_write) straight to CONFIRM (0 LLM call)
    m5, state = a.generate_next_message(
        ToolMessage(role='tool', id=m4.tool_calls[0].id, content=_exec_tool(a, m4.tool_calls[0]), error=False),
        state,
    )
    assert m5.tool_calls is None
    assert 'TRUSTED ACTION CONFIRMATION' in m5.content
    assert 'modify_pending_order_items' in m5.content
    assert len(llm_calls) == 1

    # Turn 6: User CONFIRMs items -> native replay executes items
    m6, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert len(m6.tool_calls) == 1 and m6.tool_calls[0].name == 'modify_pending_order_items'
    assert len(llm_calls) == 1

    # Turn 7: Items result -> all goals completed -> LLM produces final summary (2nd and final LLM call)
    m7, state = a.generate_next_message(
        ToolMessage(role='tool', id=m6.tool_calls[0].id, content=_exec_tool(a, m6.tool_calls[0]), error=False),
        state,
    )
    assert m7.content == 'Both address and items have been updated.'
    assert len(llm_calls) == 2

    # Audit verification
    events = _read_audit(a)
    advanced = [e for e in events if e.get('decision') == 'oneshot_auto_advanced_action']
    assert [(e['tool'], e['trigger']) for e in advanced] == [
        ('modify_pending_order_address', 'post_read'),
        ('modify_pending_order_items', 'post_write'),
    ]
    assert all(e['authorization_granted'] is False for e in advanced)
    reads = [(e['tool'], e['arguments']) for e in events if e.get('decision') == 'oneshot_shared_read']
    assert reads == [
        ('get_order_details', {'order_id': '#W1'}),
        ('get_product_details', {'product_id': 'p1'}),
    ]
    assert all(g.status == 'completed' for g in a.oneshot_plan.retained_controller.goals.values())


def test_post_analysis_direct_advancement_skips_fresh_reads(monkeypatch, tmp_path):
    """When order/user/product are already freshly observed, 0 reads are emitted and
    post_analysis advances the first unblocked write straight to CONFIRM."""
    a, db = _make_real_tool_agent(tmp_path, mode='oneshot')
    state = a.get_init_state()
    a.state_cache = copy.deepcopy(db)
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = {'#W1'}
    a.observed_product_ids = {'p1'}

    plan_payload = {
        'actions': [
            {'tool': 'modify_pending_order_items', 'known_args': _full_items('#W1')},
            {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1')},
        ]
    }
    llm_calls = []

    def fake_llm(self, message, st):
        llm_calls.append(message)
        st.messages.append(message)
        return AssistantMessage.text(None, tool_calls=[_call('analyze_actions', plan_payload, 'plan1')])

    monkeypatch.setattr(LLMAgent, '_generate_next_message', fake_llm)

    reply, state = a.generate_next_message(
        UserMessage(role='user', content='Go ahead and change both.'), state
    )
    assert len(llm_calls) == 1
    assert reply.tool_calls is None
    assert 'TRUSTED ACTION CONFIRMATION' in reply.content
    assert 'modify_pending_order_address' in reply.content
    events = _read_audit(a)
    assert not [e for e in events if e.get('decision') == 'oneshot_shared_read']
    advanced = [e for e in events if e.get('decision') == 'oneshot_auto_advanced_action']
    assert len(advanced) == 1 and advanced[0]['trigger'] == 'post_analysis'
    assert advanced[0]['authorization_granted'] is False


def test_safety_negative_controls_never_auto_advance(monkeypatch, tmp_path):
    """Conditional, incomplete, or refuted actions never auto-advance; prose preserves the plan."""
    a, db = _make_real_tool_agent(tmp_path, mode='oneshot')
    state = a.get_init_state()
    a.state_cache = copy.deepcopy(db)
    a.state_cache['orders']['#W2']['status'] = 'delivered'
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = {'#W1', '#W2'}
    a.observed_product_ids = {'p1'}

    # Case 1: conditional=True + incomplete args + refuted delivered order (#W2 cannot modify pending address)
    a.oneshot_plan.submit({
        'actions': [
            {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1'), 'conditional': True},
            {'tool': 'modify_pending_order_address', 'known_args': {'order_id': '#W1'}},
            {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W2')},
        ]
    })
    advice, read = a.oneshot_plan.analyze()
    assert read is None
    assert a.oneshot_plan.select_ready_write_action(advice) is None

    # Case 2: Ordinary language is understood in the normal model turn; it must
    # not erase the graph or silently infer an unspecified cancellation.
    a.oneshot_plan.retain()
    controller = a.oneshot_plan.retained_controller
    a.oneshot_plan.advanced_call_to_goal['oneshot_write_dummy'] = 'a1'
    monkeypatch.setattr(
        LLMAgent, '_generate_next_message',
        lambda self, m, s: (s.messages.append(m) or AssistantMessage.text('Okay, cancelled.')),
    )
    reply, state = a.generate_next_message(
        UserMessage(role='user', content='Actually wait, change my mind.'), state
    )
    assert reply.content == 'Okay, cancelled.'
    assert a.oneshot_plan.retained_controller is controller
    assert all(g.status == 'pending' for g in controller.goals.values())


def test_ablation_modes_oneshot_reads_and_oneshot_ordering(monkeypatch, tmp_path):
    """Verify ablation switches separate shared reads from ordering/advancement cleanly."""
    plan_payload = {
        'actions': [
            {'tool': 'modify_pending_order_items', 'known_args': _full_items('#W1')},
            {'tool': 'modify_pending_order_address', 'known_args': _full_address('#W1')},
        ]
    }

    # Mode 1: oneshot_reads (auto_reads=True, ordering=False, auto_advance_ready=False)
    a_reads, db = _make_real_tool_agent(tmp_path / 'reads', mode='oneshot_reads')
    assert a_reads.oneshot_plan.auto_reads is True
    assert a_reads.oneshot_plan.ordering is False
    assert a_reads.oneshot_plan.auto_advance_ready is False
    st_r = a_reads.get_init_state()
    a_reads.state_cache = copy.deepcopy(db)
    a_reads.presented_user_id = 'u1'
    a_reads.observed_user_ids = {'u1'}
    a_reads.observed_order_ids = set()
    a_reads.observed_product_ids = set()
    replies_r = iter([
        AssistantMessage.text(None, tool_calls=[_call('analyze_actions', plan_payload, 'p_r')]),
        AssistantMessage.text('LLM takes over after reads.'),
    ])
    monkeypatch.setattr(
        LLMAgent, '_generate_next_message',
        lambda self, m, s: (s.messages.append(m) or next(replies_r)),
    )
    r1, st_r = a_reads.generate_next_message(UserMessage(role='user', content='Update #W1.'), st_r)
    assert r1.tool_calls and r1.tool_calls[0].name == 'get_order_details'
    r2, st_r = a_reads.generate_next_message(
        ToolMessage(role='tool', id=r1.tool_calls[0].id, content=_exec_tool(a_reads, r1.tool_calls[0]), error=False),
        st_r,
    )
    assert r2.tool_calls and r2.tool_calls[0].name == 'get_product_details'
    r3, st_r = a_reads.generate_next_message(
        ToolMessage(role='tool', id=r2.tool_calls[0].id, content=_exec_tool(a_reads, r2.tool_calls[0]), error=False),
        st_r,
    )
    # Must hand back to LLM rather than auto-advancing write
    assert r3.content == 'LLM takes over after reads.'

    # Mode 2: oneshot_ordering (auto_reads=False, ordering=True, auto_advance_ready=True)
    a_ord, db2 = _make_real_tool_agent(tmp_path / 'ord', mode='oneshot_ordering')
    assert a_ord.oneshot_plan.auto_reads is False
    assert a_ord.oneshot_plan.ordering is True
    assert a_ord.oneshot_plan.auto_advance_ready is True
    st_o = a_ord.get_init_state()
    a_ord.state_cache = copy.deepcopy(db2)
    a_ord.presented_user_id = 'u1'
    a_ord.observed_user_ids = {'u1'}
    a_ord.observed_order_ids = set()
    a_ord.observed_product_ids = set()
    replies_o = iter([
        AssistantMessage.text(None, tool_calls=[_call('analyze_actions', plan_payload, 'p_o')]),
        AssistantMessage.text('LLM will read first.'),
    ])
    monkeypatch.setattr(
        LLMAgent, '_generate_next_message',
        lambda self, m, s: (s.messages.append(m) or next(replies_o)),
    )
    # With unobserved order, oneshot_ordering must NOT auto-dispatch read or auto-advance under-observed write
    o1, st_o = a_ord.generate_next_message(UserMessage(role='user', content='Update #W1.'), st_o)
    assert o1.content == 'LLM will read first.'
    assert not [e for e in _read_audit(a_ord) if e.get('decision') == 'oneshot_shared_read']

    # Once witnesses ARE observed, oneshot_ordering DOES auto-advance ready frontier write
    a_ord.observed_order_ids = {'#W1'}
    a_ord.observed_product_ids = {'p1'}
    a_ord.oneshot_plan.submit(plan_payload)
    advice, read = a_ord.oneshot_plan.analyze()
    assert read is None
    ready = a_ord.oneshot_plan.select_ready_write_action(advice)
    assert ready is not None and ready[1] == 'modify_pending_order_address'


def test_collection_expanded_children_bind_completed_and_advance(monkeypatch, tmp_path):
    """Collection-expanded grounded child goals bind cleanly on completion and do not linger."""
    a, db = _make_real_tool_agent(tmp_path, mode='oneshot')
    state = a.get_init_state()
    a.state_cache = copy.deepcopy(db)
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = {'#W1', '#W2'}
    a.observed_product_ids = {'p1'}

    plan_payload = {
        'actions': [
            {
                'tool': 'cancel_pending_order',
                'scope': 'all_pending_orders',
                'known_args': {'reason': 'ordered by mistake'},
            }
        ]
    }
    llm_calls = []
    scripted = iter([
        AssistantMessage.text(None, tool_calls=[_call('analyze_actions', plan_payload, 'plan_c')]),
        AssistantMessage.text('Cancelled your pending order.'),
    ])
    monkeypatch.setattr(
        LLMAgent, '_generate_next_message',
        lambda self, m, s: (llm_calls.append(m) or s.messages.append(m) or next(scripted)),
    )

    ask, state = a.generate_next_message(
        UserMessage(role='user', content='Cancel all my pending orders, ordered by mistake.'), state
    )
    assert 'TRUSTED ACTION CONFIRMATION' in ask.content
    assert 'cancel_pending_order' in ask.content
    assert '#W1' in ask.content
    assert len(llm_calls) == 1

    write, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert write.tool_calls and write.tool_calls[0].name == 'cancel_pending_order'
    assert write.tool_calls[0].arguments['order_id'] == '#W1'
    # After #W1 finishes, second expanded pending child #W2 advances directly to CONFIRM (0 extra LLM call)
    ask2, state = a.generate_next_message(
        ToolMessage(role='tool', id=write.tool_calls[0].id, content=_exec_tool(a, write.tool_calls[0]), error=False),
        state,
    )
    assert 'TRUSTED ACTION CONFIRMATION' in ask2.content
    assert '#W2' in ask2.content
    assert len(llm_calls) == 1
    assert a.oneshot_plan.retained_controller.goals['a1:#W1'].status == 'completed'

    write2, state = a.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert write2.tool_calls and write2.tool_calls[0].arguments['order_id'] == '#W2'
    done, state = a.generate_next_message(
        ToolMessage(role='tool', id=write2.tool_calls[0].id, content=_exec_tool(a, write2.tool_calls[0]), error=False),
        state,
    )
    assert done.content == 'Cancelled your pending order.'
    assert len(llm_calls) == 2
    for cid in ('a1:#W1', 'a1:#W2'):
        child = a.oneshot_plan.retained_controller.goals[cid]
        assert child.parent_template_id == 'a1'
        assert child.status == 'completed'
