import copy
import json
import pytest
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tau_oneshot_plan import generate_oneshot
from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools


def make_agent(tmp_path, mode='oneshot'):
    db = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    a = TauRetailACGAgent(tools, policy, 'dummy', {}, db, tmp_path/'audit.jsonl', graph_mode=mode)
    return a, json.loads(db.read_text())


def actions():
    return {'actions': [
        {'tool': 'modify_pending_order_address', 'known_args': {'order_id': '#W1'}},
        {'tool': 'modify_pending_order_items', 'known_args': {'order_id': '#W1',
         'item_ids': ['i1'], 'new_item_ids': ['i1_new'], 'payment_method_id': 'card_1'}}]}


def observe(a, db, orders=True):
    a.state_cache = copy.deepcopy(db)
    a.presented_user_id = 'u1'
    a.observed_user_ids = {'u1'}
    a.observed_order_ids = {'#W1', '#W2'} if orders else set()
    a.observed_product_ids = {'p1'}
    a.observed_item_ids = set()


def test_partial_action_order_without_authorization(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    advice, read = a.oneshot_plan.analyze()
    assert ('a1', 'a2') in advice['before']
    assert a.graph_controller is None
    assert a.pending_candidate is None
    assert a.oneshot_plan.controller.extractor_calls == 0
    assert 'address1' not in a.oneshot_plan.controller.goals['a1'].known_arguments


def test_shared_read_and_no_repeat(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db, orders=False)
    a.oneshot_plan.submit(actions())
    _, read = a.oneshot_plan.analyze()
    assert read and read.tool_name == 'get_order_details'
    assert read.arguments == {'order_id': '#W1'}
    msg = a.oneshot_plan.read_message(read)
    assert len(msg.tool_calls) == 1
    _, again = a.oneshot_plan.analyze()
    assert again is None


def test_native_single_action_unchanged(tmp_path, monkeypatch):
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    expected = AssistantMessage.text('What address would you like?')
    def ordinary(msg, st):
        st.messages.append(msg)
        return expected
    actual = generate_oneshot(a, ordinary, UserMessage(role='user', content='Hello'), state)
    assert actual is expected
    assert a.oneshot_plan.controller is None
    assert a.oneshot_plan.submission == 0


def test_local_call_pairing_and_no_write_dispatch(tmp_path):
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db)
    calls = 0
    def ordinary(msg, st):
        nonlocal calls
        calls += 1
        st.messages.append(msg)
        if calls == 1:
            return AssistantMessage.text(None, tool_calls=[ToolCall(id='plan1', name='analyze_actions',
                arguments=actions(), requestor='assistant')], usage={'input_tokens': 10, 'output_tokens': 2})
        assert any(t.name == 'analyze_actions' for t in a.tools)
        return AssistantMessage.text('What is the new address?', usage={'input_tokens': 20, 'output_tokens': 3})
    reply = generate_oneshot(a, ordinary, UserMessage(role='user', content='Change address and items'), state)
    assert calls == 2
    assert reply.usage == {'input_tokens': 30, 'output_tokens': 5}
    assert sum(isinstance(m, ToolMessage) and m.id == 'plan1' for m in state.messages) == 1
    assert a.oneshot_plan.controller is None
    assert a.pending_candidate is None


def test_new_user_message_discards_pending_read(tmp_path):
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db, orders=False)
    a.oneshot_plan.submit(actions())
    _, read = a.oneshot_plan.analyze()
    a.oneshot_plan.read_message(read)
    reply = generate_oneshot(a, lambda m,s: AssistantMessage.text('Understood'),
        UserMessage(role='user', content='Cancel that request'), state)
    assert not reply.tool_calls
    assert a.oneshot_plan.controller is None


def test_invalid_plan_one_feedback_no_retry_loop(tmp_path):
    a, _ = make_agent(tmp_path)
    state = a.get_init_state()
    responses = iter([AssistantMessage.text(None, tool_calls=[ToolCall(id='x', name='analyze_actions',
        arguments={'actions':[]}, requestor='assistant')]),
        AssistantMessage.text('Please provide your order number')])
    def ordinary(m,s):
        s.messages.append(m)
        return next(responses)
    reply = generate_oneshot(a, ordinary, UserMessage(role='user', content='Cancel order'), state)
    assert reply.content == 'Please provide your order number'
    assert a.oneshot_plan.controller is None
    assert any(isinstance(m, ToolMessage) and m.error for m in state.messages)
    events = [json.loads(line) for line in a.audit_path.read_text().splitlines()]
    error = next(e for e in events if e.get('decision') == 'oneshot_interface_error')
    assert error['calls'] == [{'tool': 'analyze_actions', 'arguments': {'actions': []}}]



def test_ablation_same_reads_no_order_feedback(tmp_path):
    a, db = make_agent(tmp_path, 'oneshot_reads')
    observe(a, db, orders=False)
    a.oneshot_plan.submit(actions())
    advice, read = a.oneshot_plan.analyze()
    assert 'before' not in advice and read.tool_name == 'get_order_details'


def test_original_mode_has_no_optional_tool(tmp_path):
    a, _ = make_agent(tmp_path, None)
    assert a.oneshot_plan is None
    assert not any(t.name == 'analyze_actions' for t in a.tools)


def test_required_instruction_only_in_new_arm(tmp_path):
    from acg.integrations.tau_oneshot_plan import MULTI_ACTION_INSTRUCTION
    a, _ = make_agent(tmp_path)
    state = a.get_init_state()
    assert sum(m.content == MULTI_ACTION_INSTRUCTION for m in state.system_messages) == 1
    original, _ = make_agent(tmp_path, None)
    assert not any(m.content == MULTI_ACTION_INSTRUCTION for m in original.get_init_state().system_messages)


def test_submission_audit_preserves_partial_args(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    records=[json.loads(s) for s in a.audit_path.read_text().splitlines()]
    submitted=[r for r in records if r['decision']=='oneshot_submission_accepted']
    assert len(submitted)==1
    assert submitted[0]['actions'][0]['known_args']=={'order_id':'#W1'}
    assert a.pending_candidate is None

@pytest.mark.parametrize('mode', ['oneshot', 'oneshot_reads', 'oneshot_ordering'])
def test_authentication_handoff_at_tail_once_without_extra_generation(tmp_path, mode):
    from acg.integrations.tau_oneshot_plan import generate_oneshot
    a, _ = make_agent(tmp_path, mode)
    state = a.get_init_state()
    a.presented_user_id = 'u1'
    auth = ToolCall(id='auth', name='find_user_id_by_email', arguments={'email': 'a@b.com'}, requestor='assistant')
    state.messages.append(AssistantMessage.text(None, tool_calls=[auth]))
    before = copy.deepcopy(state.system_messages)
    msg = ToolMessage(role='tool', id='auth', content='u1', error=False)
    seen = []
    def actor(message, state):
        seen.append(message)
        return AssistantMessage.text('Proceed')
    generate_oneshot(a, actor, msg, state)
    assert len(seen) == 1 and 'ACG handoff' in seen[0].content
    assert msg.content == 'u1' and state.system_messages == before
    generate_oneshot(a, actor, msg, state)
    assert len(seen) == 2 and seen[-1].content == 'u1'
