"""Regression cases for the shared interface, using real native execution."""
import copy
import json
from unittest.mock import patch

import pytest
from tau2.data_model.message import UserMessage, AssistantMessage, ToolCall
from test_planning_pilot_integration import assets, make_agent, internal, prime, plan_payload, DATA
from experiments.planning_pilot.bindings import VisibleBindings, refines_outcomes, merge_goal_update
from experiments.planning_pilot.bridge import _Problem, observed_snapshot
from experiments.planning_pilot.tau_agent import PLAN_TOOL


def unresolved():
    return {'id': 'cancel', 'description': 'Cancel the requested order', 'outcomes': [
        {'id': 'done', 'alternatives': [{'tool': 'cancel_pending_order', 'arguments': {}}]}]}


def test_question_schema_and_report_availability_follow_live_state(assets):
    agent, state, _ = make_agent(assets)
    agent._set_planning_context(state)
    schema = agent._plan_tool.openai_schema['function']['parameters']
    assert 'pattern' not in schema['$defs']['AskCandidate']['properties']['question']
    assert 'ReportCandidate' not in schema['$defs']
    agent.goal_ledger = [{'id': 'g', 'status': 'completed'}]
    agent._set_planning_context(state)
    assert 'ReportCandidate' in agent._plan_tool.openai_schema['function']['parameters']['$defs']


@pytest.mark.parametrize('invented', ['', '<order id>', 'unknown@example.com', '#W1122334'])
def test_any_unobserved_value_is_rejected_not_just_a_placeholder_blacklist(assets, invented):
    agent, state, _ = make_agent(assets)
    state.messages.append(UserMessage(role='user', content='Help with my order.'))
    agent._set_planning_context(state)
    assert agent._argument_problem('get_order_details', {'order_id': invented})
    state.messages.append(UserMessage(role='user', content='The order number is #W1122334.'))
    agent._set_planning_context(state)
    assert agent._argument_problem('get_order_details', {'order_id': '#W1122334'}) is None


def test_unknown_goal_survives_asking_and_refining_without_changing_user_intent(assets):
    agent, state, _ = make_agent(assets)
    payload = {'goals': [unresolved()], 'candidates': [
        {'id': 'identity', 'kind': 'ask', 'goal_ids': ['cancel'], 'question': 'What is your email?'}],
        'preferred_id': 'identity'}
    with patch('tau2.agent.llm_agent.generate', return_value=internal(payload)):
        message, state = agent.generate_next_message(UserMessage(role='user', content='Cancel my order.'), state)
    assert message.content == 'What is your email?'
    assert not message.tool_calls
    state.messages.append(UserMessage(role='user', content='My order is #W4082615.'))
    agent._set_planning_context(state)
    refined = copy.deepcopy(payload)
    refined['goals'][0]['outcomes'][0]['alternatives'][0]['arguments']['order_id'] = '#W4082615'
    refined['candidates'][0]['question'] = 'Why do you want to cancel it?'
    plan = agent._validate_proposal(refined)
    assert plan.goals[0].id == 'cancel'
    assert all(c.kind == 'ask' for c in plan.candidates)
    old = plan.goals[0].model_dump()['outcomes']
    changed = copy.deepcopy(old)
    changed[0]['alternatives'][0]['arguments']['order_id'] = '#OTHER'
    assert not refines_outcomes(old, changed)
    assert not refines_outcomes(old, [])


def test_failed_read_not_reselected_until_input_or_observed_state_changes(assets):
    agent, state, env = make_agent(assets)
    state.messages.append(UserMessage(role='user', content='Order #NO_SUCH_ORDER'))
    agent._set_planning_context(state)
    call = ToolCall(id='bad_read', name='get_order_details', arguments={'order_id': '#NO_SUCH_ORDER'})
    state.messages.append(AssistantMessage.text(None, tool_calls=[call]))
    result = env.get_response(call)
    agent._observe_one_tool(result, state)
    state.messages.append(result)
    agent._set_planning_context(state)
    assert 'already failed' in agent._argument_problem(call.name, call.arguments)
    state.messages.append(UserMessage(role='user', content='Correction: it is #W4082615.'))
    agent._set_planning_context(state)
    assert agent._argument_problem(call.name, {'order_id': '#W4082615'}) is None
    # A user repeating the same request is not new evidence about the old id.
    assert 'already failed' in agent._argument_problem(call.name, call.arguments)


def test_unresolved_effect_cannot_be_expanded_or_credited_as_completed(assets):
    agent, state, env = make_agent(assets)
    prime(agent, state, env, assets[1])
    agent._set_planning_context(state)
    p = plan_payload(assets[1], only='items')
    p['goals'][0]['outcomes'][0]['alternatives'][0]['arguments'] = {}
    agent._validate_proposal(p)
    assert 'Resolve the matching goal' in agent._candidate_blockers['items']


def test_generated_read_uses_same_input_checks_as_model_read(assets):
    agent, state, _ = make_agent(assets)
    # Structural planning is not execution. At runtime unresolved generated
    # reads are checked again, even when a pure diagnostic was built earlier.
    p = plan_payload(assets[1], only='items')
    plan = agent._validate_proposal(p)
    agent._set_planning_context(state)
    root = _Problem(agent, plan).build(observed_snapshot(agent), root=True)
    assert not [o for o in root.options if o.kind == 'read']


def test_unready_future_operation_does_not_prevent_a_valid_question(assets):
    agent, state, _ = make_agent(assets)
    plan = {'goals': [unresolved()], 'candidates': [
        {'id': 'later', 'kind': 'tool', 'goal_ids': ['cancel'],
         'tool': 'cancel_pending_order', 'arguments': {}},
        {'id': 'now', 'kind': 'ask', 'goal_ids': ['cancel'], 'question': 'What is your email?'}],
        'preferred_id': 'now'}
    with patch('tau2.agent.llm_agent.generate', return_value=internal(plan)) as model:
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='Cancel my order.'), state)
    assert outgoing.content == 'What is your email?'
    assert model.call_count == 1
    assert not outgoing.tool_calls
    assert 'later' in agent._candidate_blockers


def test_assistant_claims_and_tool_errors_do_not_ground_values():
    from tau2.data_model.message import ToolMessage
    sources = [AssistantMessage.text('Order #SECRET exists.'),
               ToolMessage(role='tool', id='x', content='Error: no order #BAD', error=False),
               UserMessage(role='user', content='Order #REAL')]
    binding = VisibleBindings(sources)
    assert not binding.known('#SECRET')
    assert not binding.known('#BAD')
    assert binding.known('#REAL')


def test_selecting_available_alternative_is_not_changing_a_required_goal():
    old = [{'id': 'identity', 'alternatives': [
        {'tool': 'email_lookup', 'arguments': {}},
        {'tool': 'name_lookup', 'arguments': {}}]}]
    new = [{'id': 'identity', 'alternatives': [
        {'tool': 'name_lookup', 'arguments': {'name': 'Ada'}}]}]
    assert refines_outcomes(old, new)
    assert not refines_outcomes(new, [{'id': 'identity', 'alternatives': [
        {'tool': 'name_lookup', 'arguments': {'name': 'Other'}}]}])


def test_omitted_bindings_and_completed_goals_are_not_lost_in_model_summaries():
    old = unresolved()
    old['outcomes'][0]['alternatives'][0]['arguments'] = {'order_id': '#REAL'}
    merged = merge_goal_update(old, unresolved())
    assert merged['outcomes'] == old['outcomes']
    assert refines_outcomes(old['outcomes'], merged['outcomes'])
    old['status'] = 'completed'
    assert merge_goal_update(old, unresolved()) == old


def test_unknown_inputs_to_reads_to_refined_goal_to_confirmation_and_execution(assets):
    agent, state, env = make_agent(assets)
    task = next(t for t in json.loads((DATA/'tasks.json').read_text(encoding='utf-8')) if str(t['id']) == '66')
    actions = task['evaluation_criteria']['actions']
    first = {'goals': [unresolved()], 'candidates': [{'id': 'ask', 'kind': 'ask',
        'goal_ids': ['cancel'], 'question': 'What is your name and zip code?'}], 'preferred_id': 'ask'}
    scripted = [internal(first)]
    for action in actions:
        goal = unresolved()
        if action is actions[-1]:
            goal['outcomes'][0]['alternatives'][0]['arguments'] = action['arguments']
        scripted.append(internal({'goals': [goal], 'candidates': [
            {'id': 'next', 'kind': 'tool', 'goal_ids': ['cancel'],
             'tool': action['name'], 'arguments': action['arguments']}], 'preferred_id': 'next'}))
    scripted.append(AssistantMessage.text('Your order is cancelled.'))
    incoming = UserMessage(role='user', content='Cancel my order because I no longer need it.')
    executed, confirmations = [], 0
    with patch('tau2.agent.llm_agent.generate', side_effect=scripted) as provider:
        for _ in range(14):
            outgoing, state = agent.generate_next_message(incoming, state)
            if outgoing.tool_calls:
                call = outgoing.tool_calls[0]; executed.append(call.name)
                incoming = env.get_response(call)
                assert not incoming.error
            elif 'TRUSTED ACTION CONFIRMATION' in (outgoing.content or ''):
                confirmations += 1; incoming = UserMessage(role='user', content='CONFIRM')
            elif outgoing.content == 'What is your name and zip code?':
                assert not executed
                incoming = UserMessage(role='user', content=json.dumps(actions[0]['arguments']))
            else:
                assert outgoing.content == 'Your order is cancelled.'
                break
        else:
            pytest.fail('The continuous binding/confirmation/execution loop did not finish')
    assert executed == [a['name'] for a in actions]
    assert confirmations == 1
    assert agent.goal_ledger[0]['status'] == 'completed'
    assert provider.call_count == len(scripted)
