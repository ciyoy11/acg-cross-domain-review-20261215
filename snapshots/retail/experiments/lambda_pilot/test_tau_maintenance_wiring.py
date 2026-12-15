"""Execute the real Retail wrapper using minimal Tau message test doubles.

This tests our wiring, not compatibility with an installed Tau distribution.
The fake protocol modules are scoped to import and never installed on disk.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import guided_revision as g
import retail_revision_cases as c
from retail_task_maintenance import RetailTaskMaintenance
from acg.manifest import ManifestCompiler


class Message:
    def __init__(self, **values):
        self.__dict__.update(dict(content=None, tool_calls=None, raw_data=None, cost=None,
            usage=None, generation_time_seconds=None, timestamp=None))
        self.__dict__.update(values)
    @classmethod
    def text(cls, content, **kwargs): return cls(role='assistant', content=content, **kwargs)
    def model_copy(self, update):
        result = copy.copy(self); result.__dict__ = {**self.__dict__, **update}; return result
    def model_dump(self, mode=None):
        def encode(v):
            if isinstance(v, Message): return v.model_dump()
            if isinstance(v, list): return [encode(x) for x in v]
            return v
        return {k: encode(v) for k,v in self.__dict__.items()}
    def is_tool_call(self): return bool(self.tool_calls)
    def has_text_content(self): return bool(self.content)


class Assistant(Message): pass
class User(Message): pass
class ToolResult(Message): pass
class MultiTool(Message): pass
class Call(Message): pass


def load_wrapper():
    modules = {name: ModuleType(name) for name in [
        'tau2','tau2.agent','tau2.agent.llm_agent','tau2.data_model',
        'tau2.data_model.message','tau2.utils','tau2.utils.utils']}
    modules['tau2.agent.llm_agent'].LLMAgent = object
    modules['tau2.agent.llm_agent'].LLMAgentState = SimpleNamespace
    module = modules['tau2.data_model.message']
    for name, cls in [('AssistantMessage',Assistant),('UserMessage',User),('ToolMessage',ToolResult),('MultiToolMessage',MultiTool),('ToolCall',Call)]:
        setattr(module, name, cls)
    modules['tau2.utils.utils'].get_now = lambda: 'test-time'
    spec = importlib.util.spec_from_file_location('acg.integrations._maintenance_wiring_test',
        g.pilot.ROOT / 'src/acg/integrations/tau_retail.py')
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules): spec.loader.exec_module(result)
    return result


class TauMaintenanceWiringTests(unittest.TestCase):
    def test_repair_confirm_tool_result_and_task_continuation(self):
        wrapper = load_wrapper()
        case = c.cases()[0]
        with TemporaryDirectory() as directory:
            db = dict(products={}, users={'U': dict(user_id='U', payment_methods={})},
                      orders={'O10': dict(order_id='O10', user_id='U', status='pending', items=[], payment_history=[])})
            path = Path(directory) / 'db.json'; path.write_text(json.dumps(db))
            agent = object.__new__(wrapper.TauRetailACGAgent)
            agent.db_path = path; agent.audit_path = None; agent.ablation = None
            agent.tool_manifest = ManifestCompiler.from_json(g.pilot.ROOT/'specs/retail/tools.json')
            agent.recovery_manifest = json.loads((g.pilot.ROOT/'specs/retail/recovery.json').read_text())
            agent.mutating_tool_names = {'cancel_pending_order'}
            agent.maintenance_factory = lambda host: RetailTaskMaintenance(host,
                sources={'cancel_pending_order':case['sources']}, links={'cancel_pending_order':case['links']},
                model=c.scripted_model(case), review_sources=lambda *a:dict(accepted=True),
                validator_factory=lambda *a:c.validator(case['public']), initial_specs={'cancel_pending_order':case['spec']})
            agent._reset_runtime()
            agent.presented_user_id = 'U'; agent.observed_order_ids = {'O10'}; agent.observed_user_ids = {'U'}
            call = Call(id='cancel1', name='cancel_pending_order', arguments=dict(order_id='O10',reason='no longer needed'))
            responses = [Assistant.text(None,tool_calls=[call]),Assistant.text('The order has been cancelled.')]
            def generate(message,state): state.messages.append(message); return responses.pop(0)
            agent._generate_next_message = generate
            state = SimpleNamespace(messages=[])
            live = agent.adapter.session.engine
            ask, state = agent.generate_next_message(User(role='user',content='Cancel my order.'),state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            self.assertEqual(agent.maintenance.revisions['cancel_pending_order'],1)
            replay,state = agent.generate_next_message(User(role='user',content='CONFIRM'),state)
            self.assertEqual(replay.tool_calls[0].model_dump(),call.model_dump())
            # The environment, not the maintenance module, executes this write.
            updated = {**db['orders']['O10'], 'status':'canceled'}
            done,state = agent.generate_next_message(ToolResult(role='tool',id='cancel1',content=json.dumps(updated),error=False),state)
            self.assertEqual(done.content,'The order has been cancelled.')
            self.assertEqual(agent.state_cache['orders']['O10']['status'],'canceled')
            self.assertIn((c.EFFECT,'O10'),agent.committed_receipts)
            self.assertIs(agent.adapter.session.engine,live)
            self.assertEqual(responses,[])


if __name__ == '__main__': unittest.main()
