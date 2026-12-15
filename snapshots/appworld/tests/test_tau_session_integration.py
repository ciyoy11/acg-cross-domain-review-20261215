"""Exercise both real Tau wrappers with deterministic model responses, zero API."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from acg.integrations.tau_airline import TauAirlineACGAgent
from acg.integrations.tau_retail import TauRetailACGAgent
from acg.manifest import ManifestCompiler

ROOT = Path(__file__).resolve().parents[1]


class TauSessionIntegrationTests(unittest.TestCase):
    def test_missing_user_record_is_read_then_original_write_needs_confirmation(self):
        from tests.test_interaction_repair import retail_fixture
        db, arguments = retail_fixture()
        with TemporaryDirectory() as directory:
            path=Path(directory)/'db.json';path.write_text(json.dumps(db),encoding='utf-8')
            agent=object.__new__(TauRetailACGAgent)
            agent.db_path=path;agent.audit_path=None;agent.ablation=None
            agent.tool_manifest=ManifestCompiler.from_json(ROOT/'specs/retail/tools.json')
            agent.recovery_manifest=json.loads((ROOT/'specs/retail/recovery.json').read_text())
            agent.mutating_tool_names={'exchange_delivered_order_items'}
            agent._reset_runtime();agent.presented_user_id='U1'
            agent.observed_order_ids={'O1'};agent.observed_product_ids={'P1'}
            generated=[]
            original=ToolCall(id='write1',name='exchange_delivered_order_items',arguments=arguments)
            def generate(message,state):
                generated.append(True);state.messages.append(message)
                return AssistantMessage(role='assistant',content=None,tool_calls=[original])
            agent._generate_next_message=generate
            state=LLMAgentState(system_messages=[],messages=[])
            read,state=agent.generate_next_message(UserMessage(role='user',content='Please make the exchange.'),state)
            self.assertIsNone(read.content)
            self.assertEqual(read.tool_calls[0].name,'get_user_details')
            self.assertEqual(read.tool_calls[0].arguments,{'user_id':'U1'})
            self.assertIsNone(agent.adapter.pending)
            self.assertEqual(agent.committed_receipts,set())
            result=ToolMessage(role='tool',id=read.tool_calls[0].id,requestor='assistant',
                               content=json.dumps(db['users']['U1']),error=False)
            ask,state=agent.generate_next_message(result,state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            self.assertEqual(len(generated),1)
            replay,state=agent.generate_next_message(UserMessage(role='user',content='CONFIRM'),state)
            self.assertEqual(replay.tool_calls[0].model_dump(),original.model_dump())
            self.assertEqual(len(generated),1)

    def test_airline_nested_repair_answer_then_separate_native_confirmation(self):
        with TemporaryDirectory() as directory:
            reservation={"user_id":"U1","cabin":"business","insurance":"no","status":"confirmed",
                "created_at":"2024-05-01T00:00:00","flights":[{"flight_number":"F1","date":"2024-05-20","price":100}],
                "payment_history":[{"payment_id":"card1","amount":100}],"passengers":[{"first_name":"A","last_name":"B","dob":"1990-01-01"}]}
            db={"users":{"U1":{"user_id":"U1","payment_methods":{"card1":{"source":"credit_card","id":"card1"}}}},
                "reservations":{r:{**copy.deepcopy(reservation),"reservation_id":r} for r in ['R1','R2']},
                "flights":{"F1":{"dates":{"2024-05-20":{"status":"available"}}}}}
            path=Path(directory)/'db.json';path.write_text(json.dumps(db),encoding='utf-8')
            agent=object.__new__(TauAirlineACGAgent)
            agent.db_path=path;agent.audit_path=None;agent.ablation=None
            agent.tool_manifest=ManifestCompiler.from_json(ROOT/'specs/airline/tools.json')
            agent.recovery_manifest=json.loads((ROOT/'specs/airline/recovery.json').read_text())
            agent.mutating_tool_names={'cancel_reservation'};agent._reset_runtime();agent.presented_user_id='U1'
            generations=[]
            def generate(message,state):
                generations.append(True);state.messages.append(message)
                return AssistantMessage(role='assistant',content=None,tool_calls=[
                    ToolCall(id='call-'+r,name='cancel_reservation',arguments={'reservation_id':r}) for r in ['R1','R2']])
            agent._generate_next_message=generate
            state=LLMAgentState(system_messages=[],messages=[])
            question,state=agent.generate_next_message(UserMessage(role='user',content='Please cancel these bookings.'),state)
            self.assertIn('What is the reason for cancellation?',question.content)
            ask,state=agent.generate_next_message(UserMessage(role='user',content='cancellation_reason=other'),state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            self.assertEqual(len(generations),1)
            self.assertFalse(any(b.authorized for b in agent.adapter.session.engine.bindings.values()))
            result,state=agent.generate_next_message(UserMessage(role='user',content='CONFIRM'),state)
            self.assertEqual(result.tool_calls[0].name,'cancel_reservation')
            self.assertEqual(len(generations),1)

    def run_session(self, domain, cls, db, tool, first_args, second_args, tool_result):
        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "db.json"
            db_path.write_text(json.dumps(db), encoding="utf-8")
            agent = object.__new__(cls)
            agent.db_path, agent.audit_path, agent.ablation = db_path, None, None
            agent.tool_manifest = ManifestCompiler.from_json(ROOT / "specs" / domain / "tools.json")
            agent.recovery_manifest = json.loads((ROOT / "specs" / domain / "recovery.json").read_text())
            agent.mutating_tool_names = {tool}
            agent._reset_runtime()
            agent.presented_user_id = "U1"
            if domain == "retail":
                agent.observed_user_ids.add("U1")
            else:
                agent.observed_reservation_ids.append("R1")
            queued = [ToolCall(id="call1", name=tool, arguments=first_args),
                      ToolCall(id="call2", name=tool, arguments=second_args)]
            generation_calls = []

            def generate(message, state):
                generation_calls.append(message)
                state.messages.append(message)
                return AssistantMessage(role="assistant", content=None, tool_calls=[queued.pop(0)])

            agent._generate_next_message = generate
            state = LLMAgentState(system_messages=[], messages=[])
            ask1, state = agent.generate_next_message(UserMessage(role="user", content="Please make the change."), state)
            self.assertIn("TRUSTED ACTION CONFIRMATION", ask1.content)
            engine = agent.adapter.session.engine
            replay1, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
            self.assertEqual(replay1.tool_calls[0].arguments, first_args)
            self.assertEqual(len(generation_calls), 1)
            context = next(iter(agent.adapter.session.contexts.values()))
            stable = "reservation_id" if domain == "airline" else "user_id"
            version = engine.bindings[context.atoms[stable]].version
            incoming = ToolMessage(role="tool", id="call1", requestor="assistant", content=json.dumps(tool_result), error=False)
            ask2, state = agent.generate_next_message(incoming, state)
            self.assertIn("TRUSTED ACTION CONFIRMATION", ask2.content)
            replay2, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
            self.assertEqual(replay2.tool_calls[0].arguments, second_args)
            self.assertIs(engine, agent.adapter.session.engine)
            self.assertEqual(len(generation_calls), 2)
            self.assertEqual(engine.bindings[context.atoms[stable]].version, version)
            self.assertEqual(engine.prepare(context.request()).reason, "authorization_budget_exhausted")
            self.assertTrue(any(row["event_type"] == "revision" for row in agent.adapter.session.events))

    def test_airline_two_real_wrapper_writes_and_tool_observation(self):
        old = {"first_name": "Alice", "last_name": "Lee", "dob": "1990-01-01"}
        new = {**old, "first_name": "Alicia"}
        next_value = {**new, "last_name": "Li"}
        reservation = {"reservation_id": "R1", "user_id": "U1", "passengers": [old]}
        db = {"flights": {}, "users": {}, "reservations": {"R1": reservation}}
        self.run_session("airline", TauAirlineACGAgent, db, "update_reservation_passengers",
            {"reservation_id": "R1", "passengers": [new]},
            {"reservation_id": "R1", "passengers": [next_value]}, {**reservation, "passengers": [new]})

    def test_retail_two_real_wrapper_writes_and_tool_observation(self):
        address = {"address1": "10 First Street", "address2": "", "city": "Boston", "state": "MA", "country": "USA", "zip": "02110"}
        user = {"user_id": "U1", "address": address, "payment_methods": {}}
        db = {"users": {"U1": user}, "orders": {}, "products": {}}
        first = {**address, "user_id": "U1", "address1": "20 First Street"}
        second = {**first, "address1": "30 First Street"}
        self.run_session("retail", TauRetailACGAgent, db, "modify_user_address", first, second,
                         {**user, "address": {k: v for k, v in first.items() if k != "user_id"}})
