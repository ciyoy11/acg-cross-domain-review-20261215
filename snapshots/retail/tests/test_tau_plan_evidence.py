import copy
import json
from test_tau_oneshot_plan import make_agent, observe


def collection_request():
    return {'actions': [
        {'tool': 'cancel_pending_order', 'known_args': {}, 'scope': 'all_pending_orders'},
        {'tool': 'return_delivered_order_items', 'known_args': {},
         'scope': 'all_delivered_orders', 'conditional': True}]}


def test_discover_before_order_details_no_hidden_values(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db, orders=False)
    a.oneshot_plan.submit(collection_request())
    advice, first = a.oneshot_plan.analyze()
    assert first and first.arguments == {'order_id': '#W1'}
    assert advice['refund_summary']['known_subtotal'] == 0
    assert not advice['refund_summary']['complete']
    a.observed_order_ids.add('#W1')
    advice, second = a.oneshot_plan.analyze()
    assert second and second.arguments == {'order_id': '#W2'}
    a.observed_order_ids.add('#W2')
    advice, final = a.oneshot_plan.analyze()
    assert final is None
    assert advice['refund_summary']['known_subtotal'] == 100
    reasons = [x for x in advice['missing_inputs'] if x['argument'] == 'reason']
    assert len(reasons) == 1 and len(reasons[0]['actions']) == 2
    assert a.pending_candidate is None
    assert a.oneshot_plan.controller.extractor_calls == 0


def test_conditional_return_does_not_select_all_items(tmp_path):
    a, db = make_agent(tmp_path)
    db['orders']['#W2']['status'] = 'delivered'
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    advice, _ = a.oneshot_plan.analyze()
    assert advice['refund_summary']['known_subtotal'] == 50
    assert not advice['refund_summary']['complete']
    assert 'item_ids' not in advice['actions']['a2:#W2']['known_args']
    assert advice['actions']['a2:#W2']['conditional']


def test_refunds_reuse_unchanged_branch_and_recompute_changed_order(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    payload = {'actions': [{'tool': 'cancel_pending_order', 'known_args': {'order_id': oid}}
                           for oid in ['#W1', '#W2']]}
    a.oneshot_plan.submit(payload)
    first, _ = a.oneshot_plan.analyze()
    assert first['refund_summary']['known_subtotal'] == 100
    a.state_cache['orders']['#W1']['payment_history'][0]['amount'] = 75
    second, _ = a.oneshot_plan.analyze()
    assert second['refund_summary']['known_subtotal'] == 125
    logs = [json.loads(x) for x in (tmp_path/'audit.jsonl').read_text().splitlines()]
    last = [x for x in logs if x.get('decision') == 'oneshot_consequence_summary'][-1]
    assert last['recomputed_branches'] == 1 and last['reused_branches'] == 1
    # New user turns cancel active reads, but safe content-keyed computation can be reused.
    a.oneshot_plan.clear()
    a.oneshot_plan.submit(payload)
    third, _ = a.oneshot_plan.analyze()
    assert third['refund_summary'] == second['refund_summary']


def test_collection_excludes_unrelated_observed_orders(tmp_path):
    a, db = make_agent(tmp_path)
    db['orders']['#W2']['user_id'] = 'someone_else'
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    advice, _ = a.oneshot_plan.analyze()
    assert not any(x.endswith(':#W2') for x in advice['actions'])


def test_missing_atoms_are_returned(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db, orders=False)
    a.oneshot_plan.submit({'actions': [
        {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W1'}},
        {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W2'}}]})
    advice, _ = a.oneshot_plan.analyze()
    assert any(advice['missing'].values())

def test_empty_discovered_collection_needs_no_question_or_refund(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    advice, _ = a.oneshot_plan.analyze()
    assert advice['refund_summary']['complete']
    assert not any(x['tool'] == 'return_delivered_order_items' for x in advice['missing_inputs'])


def test_full_discovery_dispatches_reads_without_llm_between(tmp_path):
    from acg.integrations.tau_oneshot_plan import generate_oneshot
    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db, orders=False)
    model_calls = []
    def ordinary(message, state):
        model_calls.append(message)
        state.messages.append(message)
        if len(model_calls) == 1:
            return AssistantMessage.text(None, tool_calls=[ToolCall(id='plan', name='analyze_actions',
                arguments=collection_request(), requestor='assistant')])
        return AssistantMessage.text('Please give a cancellation reason for the two pending orders.')
    first = generate_oneshot(a, ordinary, UserMessage(role='user', content='Cancel all pending orders and return my watch.'), state)
    assert first.tool_calls[0].name == 'get_order_details'
    for i in range(2):
        call = first.tool_calls[0]
        assert len(first.tool_calls) == 1
        oid = call.arguments['order_id']
        a.observed_order_ids.add(oid)
        first = generate_oneshot(a, ordinary, ToolMessage(id=call.id, role='tool', requestor='assistant',
            content=json.dumps(db['orders'][oid]), error=False), state)
        if i == 0:
            assert len(model_calls) == 1
    assert len(model_calls) == 2
    assert not first.tool_calls
    assert a.pending_candidate is None


def test_selected_return_amount_uses_existing_projection(tmp_path):
    a, db = make_agent(tmp_path)
    db['orders']['#W2']['status'] = 'delivered'
    observe(a, db)
    a.oneshot_plan.submit({'actions': [
        {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W1'}},
        {'tool': 'return_delivered_order_items', 'known_args': {'order_id': '#W2', 'item_ids': ['i2']}}]})
    advice, _ = a.oneshot_plan.analyze()
    assert advice['refund_summary']['complete']
    assert advice['refund_summary']['known_subtotal'] == 100
    assert any(x['argument'] == 'payment_method_id' for x in advice['missing_inputs'])
    assert a.pending_candidate is None

def test_overlapping_submissions_never_double_count_refund(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit({'actions': [
        {'tool': 'cancel_pending_order', 'known_args': {}, 'scope': 'all_pending_orders'},
        {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W1'}}]})
    advice, _ = a.oneshot_plan.analyze()
    assert advice['refund_summary']['known_subtotal'] == 100
    assert not advice['refund_summary']['complete']

def test_collection_after_identity_reads_user_before_orders(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db, orders=False)
    a.observed_user_ids.clear()
    a.oneshot_plan.submit(collection_request())
    _, read = a.oneshot_plan.analyze()
    assert read.tool_name == 'get_user_details'
    a.observed_user_ids.add('u1')
    _, read = a.oneshot_plan.analyze()
    assert read.tool_name == 'get_order_details'

def test_completed_actions_remain_in_requested_amount_scope(tmp_path):
    from acg.integrations.tau_oneshot_plan import compact_advice
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit({'actions': [
        {'tool': 'cancel_pending_order', 'known_args': {'order_id': oid, 'reason': 'no longer needed'}}
        for oid in ['#W1', '#W2']]})
    before, _ = a.oneshot_plan.analyze()
    c = a.oneshot_plan.controller
    for g in c.goals.values():
        g.status = 'completed'
    after, _ = a.oneshot_plan.analyze()
    assert not c._build_planner_obligations()[0]
    assert after['refund_summary']['known_subtotal'] == before['refund_summary']['known_subtotal'] == 100
    assert len(after['refund_summary']['branches']) == 2
    assert after['missing_inputs'] == []
    wire = compact_advice(after)['refund']
    assert wire['kind'] == 'projected_refund'
    assert wire['scope'] == 'submitted_actions_including_completed'
    assert 'not proof' in wire['note']

def test_collection_settlement_preserves_actual_child_outcomes(tmp_path):
    from acg.integrations.tau_plan_evidence import ground_collections
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    a.oneshot_plan.analyze()
    c = a.oneshot_plan.controller
    c.goals['a1:#W1'].status = 'completed'
    c.goals['a1:#W2'].status = 'cancelled_by_user'
    ground_collections(c)
    assert c.goals['a1'].status == 'settled'
    ground_collections(c)
    assert c.goals['a1:#W1'].status == 'completed'
    assert c.goals['a1:#W2'].status == 'cancelled_by_user'
    assert not c._build_planner_obligations()[0]


def test_unobserved_child_does_not_become_not_needed_or_settle(tmp_path):
    from acg.integrations.tau_plan_evidence import ground_collections
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    a.oneshot_plan.analyze()
    c = a.oneshot_plan.controller
    c.goals['a1:#W1'].status = 'completed'
    a.observed_order_ids.discard('#W2')
    ground_collections(c)
    assert c.goals['a1'].status == 'pending'
    assert c.goals['a1:#W2'].status == 'pending'


def test_last_receipt_returns_to_model_without_empty_planning_feedback(tmp_path, monkeypatch):
    from acg.integrations.tau_oneshot_plan import generate_oneshot
    from tau2.data_model.message import AssistantMessage, ToolMessage
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db)
    a.oneshot_plan.submit(collection_request())
    a.oneshot_plan.analyze()
    c = a.oneshot_plan.controller
    for g in c.goals.values():
        if g.parent_template_id == 'a1': g.status = 'completed'
    a.oneshot_plan.active_read_id = 'last'
    def forbidden():
        raise AssertionError('No planning after the final child completes')
    monkeypatch.setattr(a.oneshot_plan, 'analyze', forbidden)
    receipt = ToolMessage(role='tool', id='last', content='actual tool result', error=False)
    seen = []
    def model(message, state):
        seen.append(message)
        return AssistantMessage.text('Finished')
    generate_oneshot(a, model, receipt, state)
    assert seen == [receipt]
    assert seen[0].content == 'actual tool result'
    assert c.goals['a1'].status == 'completed'
