"""Offline wiring tests with real public Retail tools, never model API calls.

Task 41 reference arguments are test fixtures only.  They are not passed to a
natural actor, and these scripted checks are not reported as benchmark scores.
"""
import copy
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LOGURU_LEVEL", "ERROR")
pytest.importorskip("tau2")
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.tasks import Task
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.environment import get_environment
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from acg.integrations.tau_retail import TauRetailACGAgent
from experiments.planning_pilot.tau_agent import PLAN_TOOL, PlanningRetailAgent, create_planning_agent
from experiments.planning_pilot.bridge import observed_snapshot, select_proposal

DATA = ROOT / "results/principle_c_launch_20261201/complete_run/data_input"
if not DATA.exists():
    DATA = ROOT / "repos/public-download/tau2-bench-main/data/tau2/domains/retail"


@pytest.fixture
def assets():
    policy = (DATA / "policy.md").read_text(encoding="utf-8")
    task = next(t for t in json.loads((DATA / "tasks.json").read_text(encoding="utf-8")) if str(t["id"]) == "41")
    actions = task["evaluation_criteria"]["actions"]
    return policy, actions


def make_agent(assets, arm="B6", audit_path=None):
    policy, actions = assets
    env = get_environment(db=RetailDB.load(DATA / "db.json"), policy=policy)
    agent = PlanningRetailAgent(arm=arm, tools=env.get_tools(), domain_policy=policy,
        llm="offline-scripted", llm_args={}, db_path=DATA / "db.json", audit_path=audit_path)
    state = agent.get_init_state()
    return agent, state, env


def prime(agent, state, env, actions):
    # Scripted integration fixtures must expose the requested NEW address;
    # the old address in the database is not evidence for the replacement.
    state.messages.append(UserMessage(role='user', content='Please use this replacement address: '
        + json.dumps(actions[5]['arguments'])))
    for index in (0, 1, 2, 3, 7):
        action = actions[index]
        call = ToolCall(id="fixture_" + str(index), name=action["name"], arguments=copy.deepcopy(action["arguments"]))
        state.messages.append(AssistantMessage.text(None, tool_calls=[call]))
        response = env.get_response(call)
        assert not response.error, response.content
        agent._observe_one_tool(response, state)
        state.messages.append(response)
    agent.adapter.update_witness_state(state_cache=agent.state_cache,
        witness_fields=agent.global_witness_fields, evidence_ids=tuple(agent.witness_evidence))


def plan_payload(actions, *, only=None, preferred="items"):
    candidates = []
    for name, index in (("items", 9), ("address", 5)):
        if only is not None and name != only:
            continue
        action = actions[index]
        candidates.append({"id": name, "goal_ids": [name], "kind": "tool",
                           "tool": action["name"], "arguments": copy.deepcopy(action["arguments"])})
    return {"goals": [{"id": name, "description": "Requested " + name + " change", "status": "pending", "outcomes": [{"id": name, "alternatives": [{"tool": actions[9 if name == "items" else 5]["name"], "arguments": actions[9 if name == "items" else 5]["arguments"]}]}]}
                      for name in ("items", "address") if only is None or only == name],
            "candidates": candidates, "preferred_id": only or preferred}


def internal(payload, name="internal"):
    return AssistantMessage.text(None, tool_calls=[ToolCall(id=name, name=PLAN_TOOL, arguments=payload)])


def fingerprint(agent):
    return copy.deepcopy({"db": agent.state_cache, "witness": agent.global_witness_fields,
        "observed_orders": agent.observed_order_ids, "observed_products": agent.observed_product_ids,
        "adapter_state": agent.adapter.state_cache, "pending": agent.adapter.pending,
        "pending_repair": agent.adapter.pending_repair, "contexts": list(agent.adapter.session.contexts),
        "events": agent.adapter.session.events, "bindings": agent.adapter.session.engine.bindings,
        "receipts": agent.committed_receipts})


def test_b1_factory_is_exact_original_class_and_maintenance_is_off(assets, monkeypatch):
    for key in list(os.environ):
        if key.startswith("ACG_") and ("MAINTENANCE" in key or "LAMBDA" in key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ACG_PLANNING_ARM", "B1")
    monkeypatch.setenv("ACG_RETAIL_DB_PATH", str(DATA / "db.json"))
    monkeypatch.delenv("ACG_ABLATION", raising=False)
    monkeypatch.delenv("ACG_RETAIL_AUDIT_DIR", raising=False)
    policy, _ = assets
    env = get_environment(db=RetailDB.load(DATA / "db.json"), policy=policy)
    agent = create_planning_agent(env.get_tools(), policy, llm="offline-scripted", llm_args={})
    assert type(agent) is TauRetailACGAgent
    assert agent.maintenance is None
    assert PLAN_TOOL not in {tool.name for tool in agent.tools}
    assert agent.mutating_tool_names <= {tool.name for tool in agent.tools}
    assert '<native_effect_catalog>' not in agent.system_prompt


@pytest.mark.parametrize("arm,expected", [("B2", "items"), ("B3", "items"), ("B4", "address"), ("B5", "items"), ("B6", "address")])
def test_real_candidates_take_selected_native_path_only_after_trusted_confirmation(assets, arm, expected, tmp_path):
    agent, state, env = make_agent(assets, arm, tmp_path / (arm + ".jsonl"))
    _, actions = assets
    prime(agent, state, env, actions)
    before_hash = env.get_db_hash()
    response = internal(plan_payload(actions))
    with patch("tau2.agent.llm_agent.generate", return_value=response) as provider:
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="Please make both requested changes."), state)
        assert "TRUSTED ACTION CONFIRMATION" in (outgoing.content or ""), outgoing
        assert not outgoing.tool_calls
        assert env.get_db_hash() == before_hash
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
        assert provider.call_count == 1
    assert len(outgoing.tool_calls) == 1
    call = outgoing.tool_calls[0]
    wanted = actions[9 if expected == "items" else 5]
    assert call.name == wanted["name"]
    assert call.arguments == wanted["arguments"]
    assert call.name != PLAN_TOOL
    actual = env.get_response(call)
    assert not actual.error, actual.content
    assert env.get_db_hash() != before_hash
    # Observe and continue through the real wrapper, rather than stopping at selection.
    agent._observe_one_tool(actual, state)
    assert agent._execution_receipts[-1]["tool"] == call.name
    assert all(c.name != PLAN_TOOL for m in state.messages for c in (getattr(m, "tool_calls", None) or []))


@pytest.mark.parametrize("arm", ["B4", "B6"])
def test_lookahead_continues_both_effects_with_separate_real_confirmations(assets, arm):
    agent, state, env = make_agent(assets, arm)
    _, actions = assets
    prime(agent, state, env, actions)
    scripted = [internal(plan_payload(actions)), internal(plan_payload(actions, only="items"), "second"),
                AssistantMessage.text("Both changes have been processed.")]
    incoming = UserMessage(role="user", content="Change the puzzle and correct my order address.")
    executed = []
    confirmations = 0
    with patch("tau2.agent.llm_agent.generate", side_effect=scripted) as provider:
        for _ in range(9):
            outgoing, state = agent.generate_next_message(incoming, state)
            if outgoing.tool_calls:
                call = outgoing.tool_calls[0]
                assert call.name != PLAN_TOOL
                executed.append(call.name)
                incoming = env.get_response(call)
                assert not incoming.error, incoming.content
            elif "TRUSTED ACTION CONFIRMATION" in (outgoing.content or ""):
                confirmations += 1
                incoming = UserMessage(role="user", content="CONFIRM")
            else:
                assert outgoing.content == "Both changes have been processed."
                break
        else:
            pytest.fail("Scripted native continuation did not terminate")
    assert executed == ["modify_pending_order_address", "modify_pending_order_items"]
    assert confirmations == 2
    assert provider.call_count == 3
    # Every native call already in the transcript remains described by the
    # CURRENT tool schemas, including after a host-selected write. Each tool
    # result matches a preceding call and no unresolved call reaches the model.
    from tau2.utils.llm_utils import to_litellm_messages
    saw_write_history = False
    for invocation in provider.call_args_list:
        exposed = {tool.name for tool in invocation.kwargs['tools']}
        pending = set()
        for message in to_litellm_messages(invocation.kwargs['messages']):
            for call in message.get('tool_calls') or []:
                name = call['function']['name']
                assert name in exposed
                saw_write_history |= name in agent.mutating_tool_names
                pending.add(call['id'])
            if message['role'] == 'tool':
                assert message['tool_call_id'] in pending
                pending.remove(message['tool_call_id'])
        assert not pending
    assert saw_write_history


def test_speculative_diagnosis_preserves_all_real_state_and_uses_only_observed_rows(assets):
    agent, state, env = make_agent(assets)
    _, actions = assets
    assert agent.state_cache["orders"]  # Native adapter preload exists.
    assert observed_snapshot(agent) == {"users": {}, "orders": {}, "products": {}, "items": {}}
    # Candidate arguments may refer to an order, but no hidden record is revealed.
    unknown = agent._validate_proposal(plan_payload(actions))
    selected, audit = select_proposal(agent, unknown)
    assert all(row["policy_state"] != "feasible" for row in audit["diagnostic_rows"])
    prime(agent, state, env, actions)
    visible = observed_snapshot(agent)
    assert set(visible["orders"]) == {"#W9583042", "#W4082615"}
    assert len(visible["orders"]) < len(agent.state_cache["orders"])
    before = fingerprint(agent)
    selected, audit = select_proposal(agent, unknown)
    assert selected["id"] == "address"
    assert fingerprint(agent) == before
    assert audit["future_user_authorization_assumed"] is False


@pytest.mark.parametrize("arm", ["B3", "B4", "B5", "B6"])
@pytest.mark.parametrize("kind", ["read", "ask"])
def test_reads_and_questions_can_be_selected_without_simulating_answers(assets, arm, kind):
    agent, state, env = make_agent(assets, arm)
    candidate = {"id": "info", "goal_ids": ["g"], "kind": "ask", "question": "What is your order number?"}
    if kind == "read":
        candidate = {"id": "info", "goal_ids": ["g"], "kind": "tool",
                     "tool": "get_order_details", "arguments": {"order_id": "#W4082615"}}
    payload = {"goals": [{"id": "g", "description": "Help with the order"}],
               "candidates": [candidate], "preferred_id": "info"}
    before = fingerprint(agent)
    with patch("tau2.agent.llm_agent.generate", return_value=internal(payload)):
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="Help with order #W4082615."), state)
    if kind == "ask":
        assert outgoing.content == candidate["question"]
        assert not outgoing.tool_calls
    else:
        assert outgoing.tool_calls[0].name == "get_order_details"
        assert not agent.observed_order_ids
        actual = env.get_response(outgoing.tool_calls[0])
        assert not actual.error
    assert agent.state_cache == before["db"]
    assert not agent.adapter.session.contexts


def test_bad_proposal_gets_one_normal_recovery_without_technical_customer_question(assets):
    agent, state, env = make_agent(assets)
    malformed = internal({"goals": [], "candidates": [], "preferred_id": "missing"})
    recovery = internal({'goals': [{'id': 'identify', 'description': 'Identify the user to help with the request'}],
        'candidates': [{'id': 'find', 'goal_ids': ['identify'], 'kind': 'tool',
            'tool': 'find_user_id_by_name_zip',
            'arguments': {'first_name': 'Mei', 'last_name': 'Patel', 'zip': '76165'}}],
        'preferred_id': 'find'})
    state.messages.append(UserMessage(role='user', content='I am Mei Patel, zip 76165.'))
    with patch("tau2.agent.llm_agent.generate", side_effect=[malformed, recovery]) as provider:
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="Please help with my order."), state)
    assert provider.call_count == 2
    recovery_tools = {t.name for t in provider.call_args_list[1].kwargs["tools"]}
    assert PLAN_TOOL in recovery_tools
    assert recovery_tools == {t.name for t in agent._native_tools} | {PLAN_TOOL}
    assert provider.call_args_list[0].kwargs['tool_choice']['function']['name'] == PLAN_TOOL
    assert provider.call_args_list[1].kwargs['tool_choice'] == {'type': 'function', 'function': {'name': PLAN_TOOL}}
    assert outgoing.content is None
    assert outgoing.tool_calls[0].name == 'find_user_id_by_name_zip'
    assert not env.get_response(outgoing.tool_calls[0]).error


def test_b2_uses_model_preference_instead_of_first_candidate(assets):
    agent, state, env = make_agent(assets, "B2")
    _, actions = assets
    prime(agent, state, env, actions)
    payload = plan_payload(actions, preferred="address")
    assert payload["candidates"][0]["id"] == "items"
    with patch("tau2.agent.llm_agent.generate", return_value=internal(payload)):
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="Please make both changes."), state)
    assert "TRUSTED ACTION CONFIRMATION" in outgoing.content
    assert next(iter(agent.pending_calls.values())).name == "modify_pending_order_address"


def test_recovery_cannot_leak_a_second_internal_plan_or_retry_forever(assets):
    agent, state, env = make_agent(assets)
    malformed = internal({"goals": [], "candidates": [], "preferred_id": "missing"})
    with patch("tau2.agent.llm_agent.generate", side_effect=[malformed, malformed]) as provider:
        with pytest.raises(RuntimeError):
            agent.generate_next_message(UserMessage(role="user", content="Please help with my order."), state)
    assert provider.call_count == 2
    assert all(c.name != PLAN_TOOL for m in state.messages for c in (getattr(m, "tool_calls", None) or []))


def test_scripted_public_task_66_replays_in_official_evaluator_without_spec_changes(assets):
    """A compatibility check of native execution/scoring, not a model benchmark."""
    agent, state, env = make_agent(assets, "B6")
    policy, _ = assets
    task = Task.model_validate(next(t for t in json.loads((DATA / "tasks.json").read_text(encoding="utf-8")) if str(t["id"]) == "66"))
    native_manifest = copy.deepcopy(agent.tool_manifest.manifest)
    recovery_manifest = copy.deepcopy(agent.recovery_manifest)
    spec_bytes = {p: p.read_bytes() for p in (ROOT / "specs/retail").rglob("*.json")}
    actions = task.evaluation_criteria.actions
    responses = [internal({"goals": [{"id": "read_"+str(i), "description": "Identify required facts", "outcomes": [{"id": "observed", "alternatives": [{"tool": a.name, "arguments": a.arguments}]}]}], "candidates": [{"id": "r", "kind": "tool", "goal_ids": ["read_"+str(i)], "tool": a.name, "arguments": a.arguments}], "preferred_id": "r"}) for i, a in enumerate(actions[:-1])]
    cancel = actions[-1]
    responses.append(internal({"goals": [{"id": "cancel", "description": "Cancel my pending order", "outcomes": [{"id": "cancelled", "alternatives": [{"tool": cancel.name, "arguments": cancel.arguments}]}]}],
        "candidates": [{"id": "cancel", "goal_ids": ["cancel"], "kind": "tool", "tool": cancel.name,
                        "arguments": copy.deepcopy(cancel.arguments)}], "preferred_id": "cancel"}))
    responses.append(AssistantMessage.text("Your requested order is cancelled."))
    incoming = UserMessage(role="user", content="I am Aarav Lee, zip 85025. Please cancel my pending order because it is no longer needed.")
    confirmations = 0
    with patch("tau2.agent.llm_agent.generate", side_effect=responses) as provider:
        for _ in range(12):
            outgoing, state = agent.generate_next_message(incoming, state)
            if outgoing.tool_calls:
                assert len(outgoing.tool_calls) == 1
                assert outgoing.tool_calls[0].name != PLAN_TOOL
                incoming = env.get_response(outgoing.tool_calls[0])
                assert not incoming.error, incoming.content
            elif "TRUSTED ACTION CONFIRMATION" in (outgoing.content or ""):
                confirmations += 1
                incoming = UserMessage(role="user", content="CONFIRM")
            else:
                assert outgoing.content == "Your requested order is cancelled."
                break
        else:
            pytest.fail("Native cancellation did not finish")
    assert provider.call_count == len(responses)
    assert confirmations == 1
    assert agent.tool_manifest.manifest == native_manifest
    assert agent.recovery_manifest == recovery_manifest
    assert all(p.read_bytes() == data for p, data in spec_bytes.items())
    assert agent.maintenance is None
    def environment(**kwargs):
        return get_environment(db=RetailDB.load(DATA / "db.json"), policy=policy)
    reward = EnvironmentEvaluator.calculate_reward(environment, task, state.messages)
    assert reward.reward == 1.0
    assert reward.db_check.db_match
    calls = [c for m in state.messages for c in (getattr(m, "tool_calls", None) or [])]
    assert [(c.name, c.arguments) for c in calls] == [(a.name, a.arguments) for a in actions]


@pytest.mark.parametrize("arm", ["B2", "B3", "B4", "B5", "B6"])
def test_actor_advertises_all_native_schemas_but_writes_still_require_plan(assets, arm):
    agent, state, env = make_agent(assets, arm)
    exposed = {tool.name for tool in agent.tools}
    assert PLAN_TOOL in exposed
    assert agent.mutating_tool_names <= exposed
    assert exposed - {PLAN_TOOL} == {tool.name for tool in agent._native_tools}
    assert '<native_effect_catalog>' not in agent.system_prompt
    # The actual model invocation, not only a stored list, receives the interface.
    with patch("tau2.agent.llm_agent.generate", return_value=AssistantMessage.text("How can I help?")) as provider:
        agent.generate_next_message(UserMessage(role="user", content="Hello."), state)
    assert {tool.name for tool in provider.call_args.kwargs['tools']} == exposed
    assert '<task_planning>' in provider.call_args.kwargs['messages'][0].content
    assert 'NOT directly callable from your tool list' not in agent.system_prompt
    assert 'the host rejects direct effect calls' in agent.system_prompt


def test_direct_write_requires_a_complete_corrected_plan_and_does_not_auto_wrap(assets, tmp_path):
    agent, state, env = make_agent(assets, "B6", tmp_path / "corrected.jsonl")
    _, actions = assets
    prime(agent, state, env, actions)
    before_hash = env.get_db_hash()
    items = actions[9]
    bad_direct = AssistantMessage.text(None, tool_calls=[ToolCall(id="should_not_execute",
        name=items['name'], arguments=copy.deepcopy(items['arguments']))])
    with patch("tau2.agent.llm_agent.generate", side_effect=[bad_direct, internal(plan_payload(actions))]) as provider:
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="Please change both the address and puzzle."), state)
    assert provider.call_count == 2
    assert provider.call_args_list[0].kwargs['tool_choice']['function']['name'] == PLAN_TOOL
    assert provider.call_args_list[1].kwargs['tool_choice'] == {'type': 'function', 'function': {'name': PLAN_TOOL}}
    assert provider.call_args_list[0].kwargs['model'] == provider.call_args_list[1].kwargs['model']
    assert "TRUSTED ACTION CONFIRMATION" in outgoing.content
    assert not outgoing.tool_calls
    assert env.get_db_hash() == before_hash
    # The plan contains both goals and the algorithm reorders them. An automatic
    # single-write wrapper would have kept the bad direct item-first choice.
    assert len(agent.goal_ledger) == 2
    assert next(iter(agent.pending_calls.values())).name == "modify_pending_order_address"
    audit = [json.loads(line) for line in agent.audit_path.read_text(encoding="utf-8").splitlines()]
    assert len([row for row in audit if row.get('event') == 'planning_pilot_fallback']) == 1
    selections = [row for row in audit if row.get('event') == 'planning_pilot_selection']
    assert len(selections) == 1
    assert len(selections[0]['proposal']['candidates']) == 2
    assert all(c.id != "should_not_execute" for m in state.messages for c in (getattr(m, "tool_calls", None) or []))
    with patch("tau2.agent.llm_agent.generate", side_effect=AssertionError("Confirmation must not call the actor")):
        outgoing, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
    assert outgoing.tool_calls[0].name == "modify_pending_order_address"
    assert not env.get_response(outgoing.tool_calls[0]).error


@pytest.mark.parametrize("first_kind", ["bad_plan", "direct_write"])
def test_recovery_direct_write_is_infrastructure_failure_not_a_gate_bypass(assets, first_kind, tmp_path):
    agent, state, env = make_agent(assets, "B6", tmp_path / (first_kind + ".jsonl"))
    _, actions = assets
    prime(agent, state, env, actions)
    action = actions[9]
    direct = AssistantMessage.text(None, tool_calls=[ToolCall(id="forbidden_direct", name=action['name'], arguments=action['arguments'])])
    first = internal({"goals": [], "candidates": [], "preferred_id": "missing"}) if first_kind == "bad_plan" else direct
    before_hash = env.get_db_hash()
    with patch("tau2.agent.llm_agent.generate", side_effect=[first, direct]) as provider:
        with pytest.raises(RuntimeError, match="after one recovery"):
            agent.generate_next_message(UserMessage(role="user", content="Please make both requested changes."), state)
    assert provider.call_count == 2
    assert env.get_db_hash() == before_hash
    assert agent.pending_candidate is None
    assert agent.adapter.pending is None
    assert not any(c.name in agent.mutating_tool_names for m in state.messages for c in (getattr(m, "tool_calls", None) or []))
    audit = [json.loads(line) for line in agent.audit_path.read_text(encoding="utf-8").splitlines()]
    assert len([row for row in audit if row.get('event') == 'planning_pilot_interface_error']) == 1
    assert not any(row.get('event') == 'planning_pilot_selection' for row in audit)


def test_frozen_schema_has_required_goal_ids_and_no_added_alternative_contract():
    from experiments.planning_pilot.tau_agent import AskCandidate, ToolCandidate, INTERFACE_VERSION, PLAN_INSTRUCTION
    assert INTERFACE_VERSION == 'joint-execution-v5-bound-inputs'
    assert AskCandidate.model_fields['goal_ids'].is_required()
    assert ToolCandidate.model_fields['goal_ids'].is_required()
    assert 'alternative_group' not in AskCandidate.model_fields
    assert 'alternative_group' not in ToolCandidate.model_fields
    assert 'alternative_group' not in PLAN_INSTRUCTION
    assert 'Minimal valid arguments' not in PLAN_INSTRUCTION
    with pytest.raises(ValueError, match='goal_ids'):
        AskCandidate.model_validate({'id': 'ask', 'kind': 'ask', 'question': 'Which order?'})


def test_exported_plan_schema_has_complete_nested_goal_and_candidate_definitions(assets):
    from jsonschema import Draft202012Validator, ValidationError
    from acg.transport import inline_local_schema_refs
    from experiments.planning_pilot.tau_agent import Proposal
    agent, state, env = make_agent(assets)
    actual_plan_tool = next(t for t in agent.tools if t.name == PLAN_TOOL)
    assert actual_plan_tool.params is agent._active_proposal_model
    assert issubclass(actual_plan_tool.params, Proposal)
    exported = actual_plan_tool.openai_schema
    schema = exported['function']['parameters']
    assert schema == agent._active_proposal_model.model_json_schema()
    Draft202012Validator.check_schema(schema)
    assert set(schema['required']) == {'goals', 'candidates', 'preferred_id'}
    assert schema['properties']['goals']['items']['$ref'] == '#/$defs/Goal'
    branches = [schema['$defs'][branch['$ref'].rsplit('/', 1)[1]]
                for branch in schema['properties']['candidates']['items']['anyOf']]
    tool_branches = [branch for branch in branches if branch['properties']['kind']['const'] == 'tool']
    native_tools = {tool.name: tool for tool in agent._native_tools}
    assert len(branches) == 2
    assert len(tool_branches) == 1
    assert tool_branches[0]['properties']['tool']['type'] == 'string'
    goal = schema['$defs']['Goal']
    ask = schema['$defs']['AskCandidate']
    assert set(goal['required']) == {'id', 'description'}
    assert set(ask['required']) == {'id', 'goal_ids', 'kind', 'question'}
    assert set(ask['properties']) == {'id', 'goal_ids', 'kind', 'question'}
    assert ask['properties']['goal_ids']['items']['type'] == 'string'
    assert ask['properties']['kind']['const'] == 'ask'
    assert ask['additionalProperties'] is False
    for tool in tool_branches:
        assert set(tool['required']) == {'id', 'goal_ids', 'kind', 'tool', 'arguments'}
        assert set(tool['properties']) == {'id', 'goal_ids', 'kind', 'tool', 'arguments'}
        assert tool['properties']['goal_ids']['items']['type'] == 'string'
        assert tool['additionalProperties'] is False
        assert tool['properties']['arguments']['type'] == 'object'
    assert schema['additionalProperties'] is False
    # The normal exported schema and the existing optional compatibility
    # inliner describe the same complete proposal. This does not enable that
    # compatibility mode or alter the runner/model configuration.
    flattened = inline_local_schema_refs(schema)
    payload = plan_payload(assets[1])
    Draft202012Validator(schema).validate(payload)
    Draft202012Validator(flattened).validate(payload)
    payload['candidates'][0].pop('goal_ids')
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(payload)
    with pytest.raises(ValidationError):
        Draft202012Validator(flattened).validate(payload)


def test_public_plan_schema_and_runtime_agree_on_ask_tool_shapes(assets):
    from jsonschema import Draft202012Validator, ValidationError
    from acg.transport import inline_local_schema_refs
    agent, state, env = make_agent(assets)
    schema = next(t.openai_schema['function']['parameters'] for t in agent.tools if t.name == PLAN_TOOL)
    validators = [Draft202012Validator(schema), Draft202012Validator(inline_local_schema_refs(schema))]
    ask = {'id': 'a', 'goal_ids': ['g'], 'kind': 'ask', 'question': 'Which order?'}
    tool = {'id': 't', 'goal_ids': ['g'], 'kind': 'tool', 'tool': 'get_order_details',
            'arguments': {'order_id': '#W4082615'}}
    cases = [(ask, True), (tool, True), ({**ask, 'tool': 'get_order_details'}, False),
             ({**ask, 'arguments': {}}, False), ({**tool, 'question': 'Which order?'}, False),
             ({**tool, 'question': ''}, False)]
    for candidate, missing in ((ask, 'question'), (tool, 'arguments'), (tool, 'tool'),
                               (ask, 'goal_ids'), (tool, 'goal_ids')):
        bad = dict(candidate)
        bad.pop(missing)
        cases.append((bad, False))
    for candidate, valid in cases:
        payload = {'goals': [{'id': 'g', 'description': 'Help with my order'}],
                   'candidates': [candidate], 'preferred_id': candidate['id']}
        for validator in validators:
            if valid:
                validator.validate(payload)
            else:
                with pytest.raises(ValidationError):
                    validator.validate(payload)
        if valid:
            agent._validate_proposal(payload)
        else:
            with pytest.raises(ValueError):
                agent._validate_proposal(payload)
    unknown_top_field = {'goals': [{'id': 'g', 'description': 'Help'}], 'candidates': [ask],
                         'preferred_id': 'a', 'extra': 'not part of the interface'}
    for validator in validators:
        with pytest.raises(ValidationError):
            validator.validate(unknown_top_field)
    with pytest.raises(ValueError):
        agent._validate_proposal(unknown_top_field)
    # Whitespace is checked locally, not by a provider regex that can constrain
    # the generation of an entire sentence to one character.
    whitespace = {'goals': [{'id': 'g', 'description': 'Help'}],
                  'candidates': [{**ask, 'question': '   '}], 'preferred_id': 'a'}
    for validator in validators:
        validator.validate(whitespace)
    with pytest.raises(ValueError, match='nonempty'):
        agent._validate_proposal(whitespace)


def test_native_arguments_have_same_required_and_extra_fields_in_schema_and_runtime(assets):
    from jsonschema import Draft202012Validator, ValidationError
    from acg.transport import inline_local_schema_refs
    agent, state, env = make_agent(assets)
    schema = next(t.openai_schema['function']['parameters'] for t in agent.tools if t.name == PLAN_TOOL)
    validators = [Draft202012Validator(schema), Draft202012Validator(inline_local_schema_refs(schema))]
    valid = plan_payload(assets[1], only='items')
    missing = copy.deepcopy(valid)
    missing['candidates'][0]['arguments'].pop('item_ids')
    missing['candidates'][0]['arguments'].pop('new_item_ids')
    extra = copy.deepcopy(valid)
    extra['candidates'][0]['arguments']['unrecognized_field'] = 'not a native argument'
    for payload, accepted in ((valid, True), (missing, False), (extra, False)):
        original = copy.deepcopy(payload)
        for validator in validators:
            validator.validate(payload)
        actual = agent._validate_proposal(payload)
        assert actual.candidates[0].arguments == payload['candidates'][0]['arguments']
        assert (payload['candidates'][0]['id'] not in agent._candidate_blockers) == accepted
        assert payload == original


def test_native_validation_never_fills_defaults_or_coerces_dispatched_arguments(assets):
    from pydantic import BaseModel, field_validator
    from types import SimpleNamespace

    class NativeArguments(BaseModel):
        quantity: int
        limit: int = 10

        @field_validator('quantity')
        @classmethod
        def positive(cls, value):
            if value < 0:
                raise ValueError('quantity must be positive')
            return value

    agent, state, env = make_agent(assets)
    native = SimpleNamespace(name='native_validation_fixture', params=NativeArguments)
    agent._native_tools = [native]
    payload = {'goals': [{'id': 'g', 'description': 'Visible request'}],
               'candidates': [{'id': 'c', 'goal_ids': ['g'], 'kind': 'tool',
                               'tool': native.name, 'arguments': {'quantity': '7'}}],
               'preferred_id': 'c'}
    original = copy.deepcopy(payload)
    actual = agent._validate_proposal(payload)
    # The original native validator accepts this value after coercing it, but
    # validation does not replace the actual proposed value or fill limit=10.
    assert actual.candidates[0].arguments == {'quantity': '7'}
    assert isinstance(actual.candidates[0].arguments['quantity'], str)
    assert payload == original
    payload['candidates'][0]['arguments']['quantity'] = -1
    agent._validate_proposal(payload)
    assert 'quantity must be positive' in agent._candidate_blockers['c']


@pytest.mark.parametrize('answer_kind', ['text', 'read'])
def test_provider_ignoring_forced_plan_is_not_retried_or_silently_accepted(assets, answer_kind):
    agent, state, env = make_agent(assets)
    malformed = internal({'goals': [], 'candidates': [], 'preferred_id': 'missing'})
    recovered = AssistantMessage.text('Which order?')
    if answer_kind == 'read':
        recovered = AssistantMessage.text(None, tool_calls=[ToolCall(id='ignored_choice',
            name='get_order_details', arguments={'order_id': '#W4082615'})])
    with patch('tau2.agent.llm_agent.generate', side_effect=[malformed, recovered]) as provider:
        with pytest.raises(RuntimeError, match='after one recovery'):
            agent.generate_next_message(UserMessage(role='user', content='Please help with my order.'), state)
    assert provider.call_count == 2
    assert provider.call_args_list[0].kwargs['tool_choice']['function']['name'] == PLAN_TOOL
    assert provider.call_args_list[1].kwargs['tool_choice'] == {'type': 'function', 'function': {'name': PLAN_TOOL}}
    assert not agent.observed_order_ids
    assert agent.adapter.pending is None


def ready_after_item_change(assets, audit_path=None):
    """Create a real, observed state where the remaining address effect fails."""
    agent, state, env = make_agent(assets, 'B4', audit_path)
    _, actions = assets
    prime(agent, state, env, actions)
    with patch('tau2.agent.llm_agent.generate', return_value=internal(plan_payload(actions, only='items'))):
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='Please change the puzzle.'), state)
        assert 'TRUSTED ACTION CONFIRMATION' in outgoing.content
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
    assert outgoing.tool_calls[0].name == 'modify_pending_order_items'
    observed = env.get_response(outgoing.tool_calls[0])
    assert not observed.error
    agent._observe_one_tool(observed, state)
    state.messages.append(observed)
    agent.adapter.update_witness_state(state_cache=agent.state_cache,
        witness_fields=agent.global_witness_fields, evidence_ids=tuple(agent.witness_evidence))
    return agent, state, env


def test_no_candidate_uses_same_plan_interface_for_one_feedback_pass(assets, tmp_path):
    agent, state, env = ready_after_item_change(assets, tmp_path/'semantic.jsonl')
    before_hash = env.get_db_hash()
    p = plan_payload(assets[1], only='address')
    question = copy.deepcopy(p)
    question['candidates'] = [{'id': 'ask', 'kind': 'ask', 'goal_ids': ['address'],
        'question': 'This order can no longer be modified. Would you like help with something else?'}]
    question['preferred_id'] = 'ask'
    with patch('tau2.agent.llm_agent.generate', side_effect=[internal(p), internal(question)]) as provider:
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='Please change the address.'), state)
    assert provider.call_count == 2
    assert all(c.kwargs['tool_choice']['function']['name'] == PLAN_TOOL for c in provider.call_args_list)
    assert outgoing.content == question['candidates'][0]['question']
    assert not outgoing.tool_calls
    assert env.get_db_hash() == before_hash


def test_repeated_unready_plan_returns_unfinished_status_without_retry_loop(assets):
    agent, state, env = ready_after_item_change(assets)
    before_hash = env.get_db_hash()
    p = plan_payload(assets[1], only='address')
    with patch('tau2.agent.llm_agent.generate', side_effect=[internal(p), internal(p)]) as provider:
        outgoing, state = agent.generate_next_message(UserMessage(role='user', content='Please change the address.'), state)
    assert provider.call_count == 2
    assert 'not completed' in outgoing.content
    assert not outgoing.tool_calls
    assert outgoing.raw_data['planning_pilot']['execution_performed'] is False
    assert env.get_db_hash() == before_hash


@pytest.mark.parametrize('response_kind', ['empty', 'tool'])
def test_feedback_cannot_bypass_plan_interface(assets, response_kind):
    agent, state, env = ready_after_item_change(assets)
    before_hash = env.get_db_hash()
    response = AssistantMessage.text(None)
    if response_kind == 'tool':
        a = assets[1][5]
        response = AssistantMessage.text(None, tool_calls=[ToolCall(id='must_not_dispatch', name=a['name'], arguments=a['arguments'])])
    with patch('tau2.agent.llm_agent.generate', side_effect=[internal(plan_payload(assets[1], only='address')), response]) as provider:
        with pytest.raises(RuntimeError, match='after one recovery'):
            agent.generate_next_message(UserMessage(role='user', content='Please change the address.'), state)
    assert provider.call_count == 2
    assert env.get_db_hash() == before_hash
