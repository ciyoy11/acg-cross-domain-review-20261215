"""Exercise the actual Tau provider decoder, not hand-built AssistantMessages."""
import json
from pathlib import Path

import pytest
from litellm import ModelResponse
from tau2.data_model.message import UserMessage
from tau2.utils import llm_utils

from acg import transport
from test_tau_inline_goals import make_agent, delta, goals

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('config_name', ['graph_pilot_qwen27b.json', 'graph_pilot_deepseek41.json'])
@pytest.mark.parametrize('mode', ['incremental', 'proactive'])
@pytest.mark.parametrize('string_encoded', [False, True])
def test_provider_json_through_tau_decoder_and_agent_dispatch(tmp_path, monkeypatch, config_name, mode, string_encoded):
    config = json.loads((ROOT / 'configs' / config_name).read_text(encoding='utf-8'))
    agent_cfg = config['agent_model']
    agent = make_agent(tmp_path, mode)
    agent.llm = agent_cfg['requested']
    monkeypatch.setitem(transport.MODEL_ROUTES, transport.normalized_model(agent.llm), {
        'base_url': agent_cfg['endpoint'],
        'wire_model': agent_cfg['wire_model'],
        'expected_response_model': agent_cfg['required_returned'],
        'key_env': agent_cfg['key_env'],
        'message_mode': agent_cfg.get('message_mode'),
        'tool_schema_mode': agent_cfg.get('tool_schema_mode'),
    })
    state = agent.get_init_state()
    requests = []

    def completion(**request):
        # Exercise the EXACT production transport.make_payload with real server route flags
        # (including tool_schema_mode=None when unset in the real config!).
        wire_payload = transport.make_payload(
            request['model'],
            request['messages'],
            request.get('tools'),
            request.get('tool_choice'),
            {k: v for k, v in request.items() if k not in {'model', 'messages', 'tools', 'tool_choice'}},
        )
        wire_tools = wire_payload['tools']
        wire_messages = wire_payload['messages']
        requests.append((wire_tools, wire_messages))
        if agent_cfg.get('message_mode') == 'single_leading_system':
            assert not any(m['role'] == 'system' for m in wire_messages[1:])
        system_text = '\n'.join(m['content'] for m in wire_messages if m['role'] == 'system')
        schema_line = next(line for line in system_text.splitlines() if line.startswith('goal_delta_schema='))
        payload_schema = json.loads(schema_line.removeprefix('goal_delta_schema='))
        assert set(payload_schema['properties']) == {
            'through_turn', 'add', 'confirm_needed', 'mark_not_needed', 'mark_cancelled'}
        assert payload_schema['required'] == ['through_turn']
        tools_blob = json.dumps(wire_tools, ensure_ascii=False)
        assert '$ref' not in tools_blob and '$defs' not in tools_blob and '"anyOf"' not in tools_blob
        assert len(tools_blob) < 20000
        for tool in wire_tools:
            params = tool['function']['parameters']
            assert params['properties']['_acg_goals']['type'] == 'object'
            assert '_acg_goals' not in params.get('required', [])
        update = delta(add=goals())
        # Both encodings occurred/are permitted on the wire. Real Tau json.loads
        # handles the outer arguments; the ACG boundary handles the nested value.
        arguments = {'email': 'yusuf@example.com',
                     '_acg_goals': json.dumps(update) if string_encoded else update}
        provider_json = json.dumps({
            'id': 'offline', 'object': 'chat.completion', 'created': 0,
            'model': agent_cfg['wire_model'],
            'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {
                'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': 'identify', 'type': 'function', 'function': {
                        'name': 'find_user_id_by_email', 'arguments': json.dumps(arguments)}}]}}],
            'usage': {'prompt_tokens': 17, 'completion_tokens': 9, 'total_tokens': 26}})
        return ModelResponse(**json.loads(provider_json))

    monkeypatch.setattr(llm_utils, 'completion', completion)
    monkeypatch.setattr(llm_utils, 'get_response_cost', lambda response: 0.0)
    reply, state = agent.generate_next_message(UserMessage(
        role='user', content='Update my order addresses and swap W1.'), state)
    assert len(requests) == 1
    assert reply.tool_calls[0].arguments == {'email': 'yusuf@example.com'}
    assert reply.tool_calls[0].id == 'identify'
    assert len(agent.graph_controller.goals) == 2
    assert not agent.graph_controller._pending_user_turns
    assert agent.graph_controller.inline_errors == 0
    assert agent.graph_controller.extractor_calls == 0


@pytest.mark.parametrize('invalid_arguments', ['{broken', '[]'])
def test_outer_provider_arguments_failure_never_dispatches_or_claims_zero_cost(tmp_path, monkeypatch, invalid_arguments):
    agent = make_agent(tmp_path)
    agent.llm = 'openai/goal-contract-offline'
    state = agent.get_init_state()
    requests = []
    def completion(**request):
        requests.append(request)
        return ModelResponse(id='bad', object='chat.completion', created=0,
            model='goal-contract-offline', choices=[{'index': 0, 'finish_reason': 'tool_calls',
                'message': {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'bad_call', 'type': 'function', 'function': {
                        'name': 'cancel_pending_order', 'arguments': invalid_arguments}}]}}],
            usage={'prompt_tokens': 17, 'completion_tokens': 9, 'total_tokens': 26})
    monkeypatch.setattr(llm_utils, 'completion', completion)
    monkeypatch.setattr(llm_utils, 'get_response_cost', lambda response: 0.0)
    reply, state = agent.generate_next_message(UserMessage(role='user', content='Cancel W1.'), state)
    assert len(requests) == 1
    assert not reply.tool_calls and not agent.adapter.pending
    assert agent.graph_controller.inline_protocol_failed
    assert agent.graph_controller._pending_user_turns
    assert reply.raw_data['goal_protocol']['code'] == 'provider_message_decode_error'
    assert reply.raw_data['goal_protocol']['accounting_incomplete']
    assert reply.usage is None and reply.cost is None
