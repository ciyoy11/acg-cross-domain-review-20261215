import json

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.utils.llm_utils import to_litellm_messages

from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tau_retail_graph_controller import canonical_order_id, graph_arguments
from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools


def make_agent(tmp_path):
    path = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    agent = TauRetailACGAgent(tools=tools, domain_policy=policy, llm="stub", llm_args={},
                            db_path=path, audit_path=tmp_path / "audit.jsonl",
                            graph_mode="proactive")
    return agent, json.loads(path.read_text())


def goal_delta(turn=1, **changes):
    return dict(through_turn=turn, add=[], confirm_needed=[],
                mark_not_needed=[], mark_cancelled=[]) | changes


def tagged(delta, text=""):
    return "<acg_goals>" + json.dumps(delta) + "</acg_goals>" + text


def address_and_swap_goals():
    return [
        {"tool": "modify_pending_order_address", "scope_mode": "all_pending_orders", "conditional": False},
        {"tool": "modify_pending_order_items", "scope_mode": "explicit", "order_id": "#W1", "conditional": False},
    ]


def test_reads_bypass_model_and_graph_guides_before_first_write(tmp_path, monkeypatch):
    calls = []

    def generate(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return AssistantMessage.text(None, tool_calls=[ToolCall(id="identify", name="find_user_id_by_email",
                arguments={"email": "yusuf@example.com", "_acg_goals":
                           goal_delta(add=address_and_swap_goals())})])
        text = "\n".join(m.content or "" for m in kw["messages"] if m.role == "system")
        if len(calls) >= 3:
            assert "ACG_PENDING_USER_UPDATE" in text
            return AssistantMessage.text(None, tool_calls=[ToolCall(id="write_address", name="modify_pending_order_address",
                arguments=dict(order_id="#W1", address1="200 New Ave", address2="", city="NYC", state="NY", country="USA", zip="10002",
                               _acg_goals=goal_delta(2)))])
        assert "ACG_CURRENT_TASK_GRAPH" in text
        assert "must_wait_for" in text and "modify_pending_order_items" in text
        return AssistantMessage.text("What is the correct address for the orders?")

    monkeypatch.setattr("tau2.agent.llm_agent.generate", generate)
    agent, db = make_agent(tmp_path)
    state = agent.get_init_state()
    try:
        reply, state = agent.generate_next_message(UserMessage(role="user", content="Update all order addresses and swap #W1."), state)
        assert reply.tool_calls[0].name == "find_user_id_by_email"
        assert agent.graph_controller.extractor_calls == 0
        reply, state = agent.generate_next_message(ToolMessage(id="identify", role="tool", content="u1", error=False), state)
        assert len(calls) == 1
        observed = []
        read_names = []
        while reply.tool_calls:
            assert len(reply.tool_calls) == 1
            tmsgs = []
            for call in reply.tool_calls:
                read_names.append(call.name)
                if call.name == 'get_user_details':
                    result = db['users'][call.arguments['user_id']]
                else:
                    assert call.name == 'get_order_details'
                    oid = call.arguments['order_id']; observed.append(oid)
                    result = db['orders'][oid]
                tmsgs.append(ToolMessage(id=call.id, role="tool", content=json.dumps(result), error=False))
            assert len(calls) == 1
            msg = MultiToolMessage(role="tool", tool_messages=tmsgs) if len(tmsgs) > 1 else tmsgs[0]
            reply, state = agent.generate_next_message(msg, state)
        assert set(observed) == {'#W1', '#W2'}
        assert read_names.count('get_user_details') == 1
        assert len(calls) == 2
        assert not reply.tool_calls
        assert agent.adapter.pending is None
        assert agent.graph_controller.conflict_redirects == 0
        assert agent.graph_controller.shared_reads_dispatched == 3
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 1
        to_litellm_messages(state.messages)
        assert not any('ACG_CURRENT_TASK_GRAPH' in (m.content or '') for m in state.system_messages)
        reply, state = agent.generate_next_message(UserMessage(role='user',content='Use 200 New Ave, NYC NY 10002, USA.'),state)
        assert not reply.tool_calls
        assert 'CONFIRM' in reply.content
        assert agent.adapter.pending is not None
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 2
        assert agent.graph_controller.inline_errors == 0
        assert len(calls) == 3
        reply,state=agent.generate_next_message(UserMessage(role='user',content='CONFIRM'),state)
        assert reply.tool_calls[0].name=='modify_pending_order_address'
        assert agent.graph_controller.extractor_calls == 0
        assert len(calls) == 3  # Native CONFIRM replay needs no model or goal extraction.
        to_litellm_messages(state.messages)
    finally:
        agent.graph_controller.close()


def test_batched_inline_ack_and_cancellation_disable_stale_auto_reads(tmp_path):
    agent, db = make_agent(tmp_path)
    controller = agent.graph_controller
    for content in ['Update addresses and swap W1.', 'My name is Yusuf.', 'My email is yusuf@example.com.']:
        controller.on_user_message(content, '')
        read, hint = controller.before_decision(None)
        assert read is None and 'ACG_PENDING_USER_UPDATE' in hint
        assert controller.extractor_calls == 0
    agent.presented_user_id = 'u1'
    controller.on_tool_observed('find_user_id_by_email', {}, 'u1', error=False)
    read, hint = controller.before_decision(None)
    # Tool results must not invent an acknowledgement of the user's three messages.
    assert read is None and 'ACG_PENDING_USER_UPDATE' in hint
    assert [row['turn'] for row in controller._pending_user_turns] == [1, 2, 3]
    assert controller.extractor_calls == 0
    controller.consume_inline(AssistantMessage.text(tagged(
        goal_delta(3, add=address_and_swap_goals()), 'Checking those orders.'
    )))
    assert not controller._pending_user_turns
    assert controller.inline_updates == 1
    audit = [json.loads(line) for line in agent.audit_path.read_text().splitlines()]
    applied = [row for row in audit if row['decision'] == 'graph_goal_delta']
    assert applied[-1]['buffered_turns'] == [1, 2, 3]
    read, hint = controller.before_decision(None)
    assert read.name in {'get_user_details', 'get_order_details'}
    assert 'ACG_CURRENT_TASK_GRAPH' in hint
    agent.observed_user_ids.add('u1')
    controller.on_tool_observed('get_user_details', {'user_id': 'u1'}, db['users']['u1'], error=False)
    controller.before_decision(None)
    assert controller.extractor_calls == 0
    controller.on_user_message('Cancel that request', '')
    read, hint = controller.before_decision(None)
    assert read is None and 'ACG_PENDING_USER_UPDATE' in hint
    assert controller.extractor_calls == 0
    assert controller._pending_user_turns and controller.pending_goals()
    controller.consume_inline(AssistantMessage.text(tagged(goal_delta(4, mark_cancelled=[
        {'id': gid, 'source_turn': 4, 'quote': 'Cancel that request'}
        for gid in controller.goals
    ]), 'Understood.')))
    assert controller.inline_updates == 2 and controller.inline_errors == 0
    assert not controller._pending_user_turns
    reads, _ = controller.before_decision_batch(None)
    assert not reads
    assert not controller.needs_completion_review(AssistantMessage.text('All done!'))
    assert controller.extractor_calls == 0 and not controller.pending_goals()


def test_completion_review_preserves_pending_and_counts_both_generations(tmp_path, monkeypatch):
    agent, _ = make_agent(tmp_path)
    state = agent.get_init_state()
    # All records here are explicitly observed; no automatic reads should hide the completion gate.
    agent.presented_user_id = 'u1'; agent.observed_user_ids.add('u1'); agent.observed_order_ids.update({'#W1','#W2'})
    reviews = []
    generations = []
    def generate(**kw):
        generations.append(kw)
        if len(generations) == 1:
            return AssistantMessage.text(tagged(goal_delta(add=[{
                'tool':'modify_pending_order_address', 'scope_mode':'explicit',
                'order_id':'#W1', 'conditional':False
            }]), 'All done! Anything else?'),
                usage={'prompt_tokens':10,'completion_tokens':3},
                cost=0.01, generation_time_seconds=1.0)
        reviews.append(kw)
        assert any('unsent draft' in (m.content or '') for m in kw['messages'])
        return AssistantMessage.text('What address should I use for #W1?',
            usage={'prompt_tokens':20,'completion_tokens':4}, cost=0.02,
            generation_time_seconds=2.0)
    # Completion review now uses the same model boundary as ordinary generation.
    monkeypatch.setattr('tau2.agent.llm_agent.generate', generate)
    try:
        reply,state=agent.generate_next_message(UserMessage(role='user',content='Please update #W1 address.'),state)
        assert len(reviews)==1
        assert reply.content=='What address should I use for #W1?'
        assert reply.usage=={'prompt_tokens':30,'completion_tokens':7}
        assert reply.cost == 0.03 and reply.generation_time_seconds == 3.0
        assert len(generations) == 2
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 1
        assert agent.graph_controller.inline_errors == 0
        assert agent.graph_controller.pending_goals()
        assert not any(m.content=='All done! Anything else?' for m in state.messages)
        to_litellm_messages(state.messages)
    finally:agent.graph_controller.close()


def test_order_spelling_matches_observation_candidate_and_success_without_false_review(tmp_path):
    agent, db = make_agent(tmp_path)
    controller = agent.graph_controller
    agent.presented_user_id = 'u1'
    agent.observed_user_ids.add('u1')
    controller.on_user_message('Change W1 address.', '')
    controller.consume_inline(AssistantMessage.text(tagged(goal_delta(add=[{
        'tool': 'modify_pending_order_address', 'scope_mode': 'explicit',
        'order_id': 'W1', 'conditional': False
    }]), 'Which address should I use?')))
    goal = next(iter(controller.goals.values()))
    assert goal.order_id == '#W1' and goal.known_arguments['order_id'] == '#W1'
    assert any(r.arguments.get('order_id') == '#W1' for r in controller._build_read_candidates())
    controller.on_user_message('Yes, #W1.', '')
    controller.consume_inline(AssistantMessage.text(tagged(goal_delta(2, add=[{
        'tool': 'modify_pending_order_address', 'scope_mode': 'explicit',
        'order_id': '#W1', 'conditional': False
    }]), 'I understand which order you mean.')))
    assert len(controller.goals) == 1
    assert controller.inline_updates == 2 and controller.inline_errors == 0
    assert controller.extractor_calls == 0
    arguments = {'order_id': 'W1', 'address1': '200 New Ave'}
    controller._build_planner_obligations([('modify_pending_order_address', arguments)])
    assert arguments['order_id'] == 'W1'
    controller.on_tool_observed('modify_pending_order_address', {'order_id': '#W2'}, db['orders']['#W2'], error=False)
    assert goal.status == 'pending'
    controller.on_tool_observed('modify_pending_order_address', {'order_id': '#W1'}, db['orders']['#W1'], error=True)
    assert goal.status == 'pending'
    controller.on_tool_observed('modify_pending_order_address', {'order_id': '#W1'}, db['orders']['#W1'], error=False)
    assert goal.status == 'completed'
    assert not controller.pending_goals()
    assert not controller.needs_completion_review(AssistantMessage.text('All done!'))


def test_order_normalization_preserves_distinct_entities_and_original_payload():
    assert canonical_order_id(' W5056519 ') == '#W5056519'
    assert canonical_order_id('#W5056519') == '#W5056519'
    assert canonical_order_id('W001') != canonical_order_id('W1')
    assert canonical_order_id('W1') != canonical_order_id('W2')
    assert canonical_order_id('other-id') == 'other-id'
    assert canonical_order_id('') is None
    payload = {'order_id': 'W1', 'items': ['i1']}
    normalized = graph_arguments(payload)
    normalized['items'].append('i2')
    assert payload == {'order_id': 'W1', 'items': ['i1']}
    assert normalized['order_id'] == '#W1'
