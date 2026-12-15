"""Real public Retail tools/evaluator; scripted actor and reviewer, no API use.

Reference actions drive this compatibility test only. Its reward is not an
experimental success-rate measurement and is not passed to maintenance models.
"""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.tasks import Task
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.environment import get_environment
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from acg.integrations.tau_retail import TauRetailACGAgent
from original_acg_maintenance import OriginalACGMaintenance

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/principle_c_launch_20261201/complete_run/data_input'


class OriginalPublicTauTests(unittest.TestCase):
    def test_real_retail_task_continuation_and_official_database_evaluation(self):
        tasks = json.loads((DATA / 'tasks.json').read_text(encoding='utf-8'))
        task = Task.model_validate(next(t for t in tasks if str(t['id']) == '66'))
        self.assertIsNone(task.initial_state)
        policy = (DATA / 'policy.md').read_text(encoding='utf-8')
        base = RetailDB.load(DATA / 'db.json')
        def environment(**kwargs):
            return get_environment(db=base, policy=policy)
        def proposer(_):
            self.fail('Correct original specification should not need a repair')
        reviews = []
        def reviewer(messages):
            payload = json.loads(messages[-1]['content']); reviews.append(payload)
            return {'accepted': True, 'coverage': [{'source_id': s, 'rule_ids': []}
                    for s in payload['sources']]}
        def factory(agent):
            return OriginalACGMaintenance(agent, {'mode': 'original_acg'}, proposer, reviewer)
        factory.resets_original_manifest = True
        outcomes = []
        with patch('tau2.agent.llm_agent.generate', side_effect=AssertionError('Unexpected paid model call')):
            for enhanced in (False, True):
                env = environment()
                agent = TauRetailACGAgent(tools=env.get_tools(), domain_policy=policy,
                    llm='offline-scripted', llm_args={}, db_path=DATA/'db.json', audit_path=None,
                    maintenance_factory=factory if enhanced else None)
                state = agent.get_init_state()
                original_manifest = copy.deepcopy(agent.tool_manifest.manifest)
                responses = [AssistantMessage.text(None, tool_calls=[ToolCall(id=f'call-{i}',
                    name=a.name, arguments=copy.deepcopy(a.arguments))])
                    for i, a in enumerate(task.evaluation_criteria.actions)]
                responses.append(AssistantMessage.text('The requested order has been cancelled.'))
                def actor(message, state):
                    state.messages.append(message)
                    return responses.pop(0)
                agent._generate_next_message = actor
                incoming = UserMessage(role='user', content='Please cancel my pending order; I no longer need it.')
                confirmations = 0
                for _ in range(20):
                    outgoing,state = agent.generate_next_message(incoming,state)
                    if outgoing.tool_calls:
                        self.assertEqual(len(outgoing.tool_calls),1)
                        incoming = env.get_response(outgoing.tool_calls[0])
                        self.assertFalse(incoming.error, incoming.content)
                    elif 'TRUSTED ACTION CONFIRMATION' in (outgoing.content or ''):
                        confirmations += 1
                        incoming = UserMessage(role='user', content='CONFIRM')
                    else:
                        self.assertEqual(outgoing.content,'The requested order has been cancelled.')
                        break
                else:
                    self.fail('Task failed to finish')
                self.assertEqual(responses, [])
                self.assertEqual(confirmations, 1)
                self.assertEqual(agent.tool_manifest.manifest, original_manifest)
                reward = EnvironmentEvaluator.calculate_reward(environment, task, state.messages)
                self.assertEqual(reward.reward, 1.0)
                self.assertTrue(reward.db_check.db_match)
                if enhanced:
                    self.assertEqual(agent.maintenance.revisions,{})
                    self.assertEqual(agent.maintenance.extensions.revisions,{})
                    self.assertEqual(len(agent.maintenance.lifecycles),7)
                outcomes.append((env.get_db_hash(), reward.reward))
        self.assertEqual(len(reviews),1)
        self.assertEqual(outcomes[0],outcomes[1])


if __name__=='__main__':unittest.main()
