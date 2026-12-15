"""Real public Tau interfaces with scripted responses and no model/network calls.

Run in the project .venv-tau with the public Tau package installed. This checks
runtime compatibility, not model-generated rule quality or benchmark accuracy.
"""
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/lambda_pilot'))

from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.environment.tool import Tool

from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tool_catalog import build_tool_catalog
from domain_lambda import DomainLambdaMaintenance, bundle_entries
from tests.test_executable_spec import fixture


class PublicTauDomainTests(unittest.TestCase):
    def setUp(self):
        # Catch any accidentally introduced model call or network request.
        for target in ('tau2.agent.llm_agent.generate', 'tau2.utils.llm_utils.completion',
                       'socket.create_connection', 'socket.socket.connect'):
            stub = patch(target, side_effect=AssertionError('No model or network calls in this test'))
            stub.start()
            self.addCleanup(stub.stop)

    def make_agent(self):
        bundle, _ = fixture()
        records = {'O1': {'owner': 'U', 'status': 'pending', 'address': 'A'},
                   'O2': {'owner': 'U', 'status': 'pending', 'address': 'Z'}}

        def read_order(order_id: str) -> dict:
            """Read the order's owner, status and current address.

            Args:
                order_id: Exact order identifier.
            """
            return copy.deepcopy(records[order_id])

        def change_address(order_id: str, address: str) -> dict:
            """Change the address of an owned pending order after confirmation.

            Args:
                order_id: Exact order identifier.
                address: New address supplied by the customer.
            """
            records[order_id]['address'] = address
            return copy.deepcopy(records[order_id])

        read_order.__tool_type__ = 'read'
        change_address.__tool_type__ = 'write'
        tools = [Tool(read_order), Tool(change_address)]
        generation_calls = []

        def proposer(messages):
            generation_calls.append(copy.deepcopy(messages))
            if len(generation_calls) == 1:
                return {'queries': [{'tool': name, 'target': '*'}
                                    for name in ['sources', 'upstream', 'downstream']]}
            return {'proposal': {'diagnosis': 'extend', 'explanation': 'Compile the declared policy.',
                    'evidence': ['policy'], 'bundle': copy.deepcopy(bundle),
                    'source_links': {ref: ['policy', 'tool:change_address', 'tool:read_order']
                                     for ref in bundle_entries(bundle)}}}

        def reviewer(messages):
            payload = json.loads(messages[-1]['content'])
            if 'slots' in payload:
                return {'updates': []}
            return {'accepted': True, 'covered_sources': list(payload['sources'])}

        def factory(agent):
            return DomainLambdaMaintenance(agent, {'arm': 'full'}, proposer, reviewer)
        factory.generated_only = True
        agent = TauRetailACGAgent(tools=tools,
            domain_policy='Only an authenticated owner may change a pending order address after confirming the consequence.',
            llm='offline-scripted', llm_args={}, db_path=Path('must-not-read-a-benchmark-db.json'),
            audit_path=None, maintenance_factory=factory)
        state = agent.get_init_state()
        self.assertIsInstance(state, LLMAgentState)
        agent.presented_user_id = 'U'
        original = ToolCall(id='write1', name='change_address', arguments={'order_id': 'O1', 'address': 'B'})
        responses = [AssistantMessage.text(None, tool_calls=[original]), AssistantMessage.text('Updated.')]

        def actor(message, state):
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            else:
                state.messages.append(message)
            return responses.pop(0)
        agent._generate_next_message = actor
        return agent, state, records, original, generation_calls

    def execute(self, agent, message, state, *, multi=False):
        call = message.tool_calls[0]
        native = next(tool for tool in agent.tools if tool.name == call.name)
        result = native(**call.arguments)
        incoming = ToolMessage(role='tool', id=call.id, requestor='assistant',
                               content=json.dumps(result), error=False)
        if multi:
            incoming = MultiToolMessage(role='tool', tool_messages=[incoming])
        return agent.generate_next_message(incoming, state)

    def test_real_tools_messages_read_resume_confirm_execute_and_continue(self):
        agent, state, records, original, generations = self.make_agent()
        catalog = build_tool_catalog(agent.tools)
        self.assertFalse(catalog['read_order']['mutates_state'])
        self.assertTrue(catalog['change_address']['mutates_state'])
        self.assertEqual(catalog['change_address']['parameters']['properties']['address']['description'],
                         'New address supplied by the customer.')
        read, state = agent.generate_next_message(UserMessage(role='user', content='Change O1 to address B.'), state)
        self.assertIsInstance(read, AssistantMessage)
        self.assertEqual(read.tool_calls[0].name, 'read_order')
        self.assertEqual(records['O1']['address'], 'A')
        ask, state = self.execute(agent, read, state, multi=True)
        self.assertIn('TRUSTED ACTION CONFIRMATION', ask.content)
        replay, state = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
        self.assertEqual(replay.tool_calls[0].model_dump(), original.model_dump())
        self.assertEqual(records['O1']['address'], 'A')
        done, state = self.execute(agent, replay, state)
        self.assertEqual(done.content, 'Updated.')
        self.assertEqual(records['O1']['address'], 'B')
        self.assertEqual(records['O2']['address'], 'Z')
        self.assertEqual(len(generations), 2)
        self.assertEqual(agent.state_cache, {})
        # Every stored message must survive the public model's own serialization.
        restored = LLMAgentState.model_validate_json(state.model_dump_json())
        self.assertEqual(len(restored.messages), len(state.messages))

    def test_real_host_tool_update_retires_pending_confirmation(self):
        agent, state, records, _, _ = self.make_agent()
        read, state = agent.generate_next_message(UserMessage(role='user', content='Change O1 to B.'), state)
        _, state = self.execute(agent, read, state)
        self.assertIsNotNone(agent.adapter.pending)

        def read_order(order_id: str) -> dict:
            """Updated order observation contract."""
            return copy.deepcopy(records[order_id])
        read_order.__tool_type__ = 'read'
        actual_tool = Tool(read_order)
        agent.register_native_tool(actual_tool)
        self.assertIsNone(agent.adapter.pending)
        self.assertEqual(agent.maintenance.observations, [])
        self.assertIs(agent.maintenance.registry.get_tool('read_order'), actual_tool)
        response, _ = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
        self.assertFalse(response.tool_calls)
        self.assertEqual(records['O1']['address'], 'A')


if __name__ == '__main__':
    unittest.main()
