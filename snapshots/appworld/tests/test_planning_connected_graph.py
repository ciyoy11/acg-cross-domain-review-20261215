"""Continuous native-environment tests of goal expansion and grant lifecycle."""
import copy
from unittest.mock import patch

import pytest
from tau2.data_model.message import UserMessage, AssistantMessage
from test_planning_pilot_integration import assets, make_agent, prime, plan_payload, internal, fingerprint
from test_planning_joint_execution import joint_goal
from experiments.planning_pilot.bridge import _Problem, observed_snapshot, select_proposal, AuthoritySnapshot, conditional_approval
from experiments.planning_pilot.planner import choose_action


def problem_for(assets, only='items'):
    agent, state, env = make_agent(assets)
    prime(agent, state, env, assets[1])
    payload = plan_payload(assets[1], only=only)
    payload['goals'] = [joint_goal(assets[1])]
    for candidate in payload['candidates']:
        candidate['goal_ids'] = ['both']
    plan = agent._validate_proposal(payload)
    problem = _Problem(agent, plan)
    return agent, state, env, problem, problem.build(observed_snapshot(agent), root=True), payload


def test_graph_connects_goals_evidence_proofs_grants_and_effects(assets):
    agent, _, _, problem, root, _ = problem_for(assets)
    graph = root.payload['graph']
    kinds = {n['kind'] for n in graph.nodes.values()}
    assert {'goal', 'outcome', 'proof', 'authorization', 'confirm', 'effect', 'consequence'} <= kinds
    assert all(s in graph.nodes and t in graph.nodes for s, t, _ in graph.edges)
    first = next(o for o in root.options if o.kind == 'confirm')
    selected = choose_action(root, representation='graph', strategy='greedy', successor=problem.successor)
    assert selected.audit['graph_lookups'] > 0
    reached = graph.downstream(['step:' + first.option_id])
    assert any(graph.nodes[n]['kind'] == 'outcome' for n in reached)
    assert any(graph.nodes[n]['kind'] == 'authorization' for n in reached)


def test_conditional_grant_must_be_consumed_once_and_never_touches_live_state(assets):
    agent, _, _, problem, root, _ = problem_for(assets)
    before = fingerprint(agent)
    confirm = next(o for o in root.options if o.kind == 'confirm' and o.payload['tool'] == 'modify_pending_order_address')
    approved = problem.successor(root, confirm)
    assert approved.payload['authority'].conditional
    assert approved.completed == root.completed
    effect = next(o for o in approved.options if o.option_id == confirm.payload['id'])
    assert effect.executable
    executed = problem.successor(approved, effect)
    assert len(executed.completed) == 1
    # Re-propose the same call in the simulated post-dispatch session: its one
    # execution has been consumed. It must require another genuine approval.
    diagnosis = problem.diagnose(effect.payload, executed.payload['snapshot'],
        authority=executed.payload['authority'], path=('repeat-after-dispatch',))
    assert diagnosis[3] is True
    assert fingerprint(agent) == before
    assert agent.adapter.pending is None


def test_changed_quote_invalidates_hypothetical_approval(assets):
    agent, _, _, problem, root, _ = problem_for(assets)
    before = fingerprint(agent)
    confirm = next(o for o in root.options if o.option_id == 'confirm:items')
    approved = problem.successor(root, confirm)
    changed = copy.deepcopy(approved.payload['snapshot'])
    new_item = confirm.payload['arguments']['new_item_ids'][0]
    changed_count = 0
    for product in changed['products'].values():
        if new_item in product['variants']:
            product['variants'][new_item]['price'] += 10
            changed_count += 1
    assert changed_count == 1
    refreshed = problem.build(changed, authority=approved.payload['authority'],
        selected=frozenset(approved.payload['selected']), committed_next='items')
    assert not next(o for o in refreshed.options if o.option_id == 'items').executable
    assert next(o for o in refreshed.options if o.option_id == 'confirm:items').executable
    assert fingerprint(agent) == before


def test_confirmation_cannot_approve_a_different_action(assets):
    agent, _, _, problem, root, _ = problem_for(assets)
    confirm = next(o for o in root.options if o.kind == 'confirm' and o.payload['tool'] == 'modify_pending_order_address')
    approved = problem.successor(root, confirm)
    items = next(o for o in approved.options if o.option_id == 'items')
    assert not items.executable
    assert any(o.option_id == 'confirm:items' for o in approved.options)
    with pytest.raises(TypeError):
        conditional_approval(agent.adapter, observed_snapshot(agent))


def test_expanded_candidate_survives_real_confirm_execute_and_next_turn(assets):
    agent, state, env, _, _, payload = problem_for(assets)
    # The model lists only the item change. The stored explicit goal has both
    # required outcomes; expansion supplies the address action before selection.
    with patch('tau2.agent.llm_agent.generate', return_value=internal(payload)):
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='Make both changes.'), state)
    assert 'TRUSTED ACTION CONFIRMATION' in outgoing.content
    outgoing, state = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    first = outgoing.tool_calls[0]
    assert first.name == 'modify_pending_order_address'
    result = env.get_response(first)
    assert not result.error
    # On the next turn, the model omits the previous goal completely. It is
    # restored from the persistent ledger; its remaining item change is expanded.
    read = {'id': 'read', 'kind': 'tool', 'tool': 'get_order_details',
            'arguments': {'order_id': first.arguments['order_id']}, 'goal_ids': ['check']}
    next_payload = {'goals': [{'id': 'check', 'description': 'Check the order'}],
                    'candidates': [read], 'preferred_id': 'read'}
    with patch('tau2.agent.llm_agent.generate', return_value=internal(next_payload)):
        outgoing, state = agent.generate_next_message(result, state)
    assert any(g['id'] == 'both' and g['status'] == 'pending' for g in agent.goal_ledger)
    assert 'TRUSTED ACTION CONFIRMATION' in outgoing.content
    outgoing, state = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    second = outgoing.tool_calls[0]
    assert second.name == 'modify_pending_order_items'
    result = env.get_response(second)
    assert not result.error
    agent._observe_one_tool(result, state)
    assert next(g for g in agent.goal_ledger if g['id'] == 'both')['status'] == 'completed'


def test_flat_and_indexed_graph_select_same_path_on_same_state(assets):
    _, _, _, problem, root, _ = problem_for(assets)
    decisions = [choose_action(root, representation=mode, strategy='lookahead',
                 successor=problem.successor, horizon=3, timeout_ms=10000) for mode in ('flat', 'graph')]
    assert decisions[0].path == decisions[1].path
    assert decisions[0].audit['flat_requirement_checks'] > 0
    assert decisions[1].audit['graph_lookups'] > 0


def test_unlisted_alternative_is_expanded_when_proposed_one_is_refuted(assets):
    agent, state, env = make_agent(assets)
    prime(agent, state, env, assets[1])
    payload = plan_payload(assets[1], only='items')
    valid = copy.deepcopy(payload['candidates'][0])
    invalid_args = copy.deepcopy(valid['arguments'])
    invalid_args['payment_method_id'] = 'not_owned_by_user'
    payload['candidates'][0]['arguments'] = invalid_args
    payload['goals'][0]['outcomes'][0]['alternatives'] = [
        {'tool': valid['tool'], 'arguments': invalid_args},
        {'tool': valid['tool'], 'arguments': valid['arguments']}]
    plan = agent._validate_proposal(payload)
    assert len(plan.candidates) == 2
    selected, audit = select_proposal(agent, plan)
    assert selected['arguments'] == valid['arguments']
    assert any(row['policy_state'] == 'refuted' for row in audit['diagnostic_rows'])


def test_incomplete_outcome_waits_while_model_requests_prerequisite_information(assets):
    agent, _, _ = make_agent(assets)
    plan = agent._validate_proposal({
        'goals': [{'id': 'cancel', 'description': 'Cancel the order', 'outcomes': [
            {'id': 'cancelled', 'alternatives': [{'tool': 'cancel_pending_order',
                'arguments': {'order_id': '#W4082615'}}]}]},
            {'id': 'identify', 'description': 'Identify order owner'}],
        'candidates': [{'id': 'identify', 'goal_ids': ['identify'], 'kind': 'ask',
                        'question': 'What is your email?'}], 'preferred_id': 'identify'})
    cancellation = [c for c in plan.candidates if 'cancel' in c.goal_ids]
    assert cancellation == []
    assert plan.goals[0].status == 'pending'
    assert plan.candidates[0].question == 'What is your email?'


def test_past_execution_does_not_complete_a_new_request(assets):
    agent, _, _ = make_agent(assets)
    action = assets[1][5]
    agent._execution_receipts.append({'tool': action['name'], 'arguments': action['arguments']})
    payload = plan_payload(assets[1], only='address')
    payload['goals'][0]['status'] = 'completed'
    payload['candidates'] = [{'id': 'done', 'kind': 'report', 'text': 'Done'}]
    payload['preferred_id'] = 'done'
    plan = agent._validate_proposal(payload)
    assert plan.goals[0].status == 'pending'
    assert 'done' in agent._candidate_blockers
