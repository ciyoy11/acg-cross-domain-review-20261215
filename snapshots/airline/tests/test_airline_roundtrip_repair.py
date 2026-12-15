import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from acg.integrations.tau_read_repair import plan_read
from acg.integrations.tau_airline import TauAirlineACGAgent
from tau2.data_model.message import AssistantMessage, ToolCall

ROOT = Path(__file__).resolve().parents[1]
PLANS = json.loads((ROOT/'specs/airline/recovery.json').read_text())['witness_read_plans']
TOOLS = json.loads((ROOT/'specs/airline/tools.json').read_text())

@pytest.mark.parametrize('flight_type,reverse', [('one_way',False),('round_trip',True)])
@pytest.mark.parametrize('in_record', [False,True])
def test_read_candidates_cover_declared_return_without_guessing_one_way(flight_type,reverse,in_record):
    route = dict(origin='A',destination='B',flight_type=flight_type)
    args = {'flights':[{'flight_number':'F1','date':'2024-05-26'},
                       {'flight_number':'F2','date':'2024-05-28'},
                       {'flight_number':'F3','date':'2024-05-28'}]}
    context = dict(arguments=args if in_record else {**args,**route},
                   record=route if in_record else {}, identity='U',request_id='R',write={'tool':'book'})
    original = copy.deepcopy(context)
    repair = {'native_witness_tools':{'resolved_candidate_flights':['search_direct_flight','search_onestop_flight']}}
    attempted=set(); calls=[]
    for _ in range(20):
        read=plan_read(repair,PLANS,TOOLS,context,attempted)
        if read is None:break
        calls.append(read);attempted.add(read['attempt_key'])
    assert len(calls)==(8 if reverse else 4)
    for producer in ['search_direct_flight','search_onestop_flight']:
        assert any(c['tool']==producer and c['arguments']==dict(origin='A',destination='B',date='2024-05-26') for c in calls)
        assert any(c['tool']==producer and c['arguments']==dict(origin='B',destination='A',date='2024-05-28') for c in calls)==reverse
    assert context==original


def test_unresolved_route_dispatches_nothing():
    repair={'native_witness_tools':{'resolved_candidate_flights':['search_direct_flight']}}
    ctx=dict(arguments={'flights':[{'date':'2024-05-28'}]},record={},request_id='R',write={})
    assert plan_read(repair,PLANS,TOOLS,ctx,set()) is None


def agent_stub():
    agent=object.__new__(TauAirlineACGAgent)
    agent.plan=None
    agent._append_audit=Mock()
    agent._guard_model_confirmation=lambda candidate,state:candidate
    return agent


def test_exhausted_evidence_is_internal_and_new_write_returns_to_mediator():
    agent=agent_stub(); state=SimpleNamespace(messages=[])
    old=AssistantMessage.text(None,tool_calls=[ToolCall(id='old',name='book_reservation',arguments={},requestor='assistant')],usage={'input_tokens':10,'output_tokens':2})
    revised=AssistantMessage.text(None,tool_calls=[ToolCall(id='new',name='book_reservation',arguments={'user_id':'U'},requestor='assistant')],usage={'input_tokens':7,'output_tokens':3})
    agent._generate_next_message=Mock(return_value=revised)
    agent._mediate_candidate=Mock(return_value=('mediated',state))
    outcome=SimpleNamespace(repair={'native_witness_tools':{'flights':['search_direct_flight']}},reason='native_witness_repair_required')
    assert agent._handoff_evidence_repair(outcome,old,state)==('mediated',state)
    internal=agent._generate_next_message.call_args.args[0]
    assert internal.role=='system'
    received=agent._mediate_candidate.call_args.args[0]
    assert received.tool_calls[0].id=='new'
    assert received.usage=={'input_tokens':17,'output_tokens':5}
    assert not agent._evidence_handoff_active


def test_repeated_handoff_is_bounded_and_does_not_display_internal_atoms():
    agent=agent_stub();agent._evidence_handoff_active=True
    agent._generate_next_message=Mock(side_effect=AssertionError('No second retry'))
    state=SimpleNamespace(messages=[])
    outcome=SimpleNamespace(repair={'native_witness_tools':{'secret_atom':['read']}},reason='duplicate_repair_frontier_suppressed')
    reply,_=agent._handoff_evidence_repair(outcome,AssistantMessage.text('INTERNAL secret_atom'),state)
    assert not reply.tool_calls and 'secret_atom' not in reply.content
    assert 'not been executed' in reply.content


def test_preflight_uses_the_official_runtime_policy():
    import importlib.util
    spec=importlib.util.spec_from_file_location('airline_preflight',ROOT/'probe_lambda_reviews.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import sys
    sys.path.insert(0,str(ROOT))
    from tau2.domains.airline.environment import get_environment
    env=get_environment()
    config=json.loads((ROOT/'configs/airline/unified-deepseek41.json').read_text())
    policy=module.review_policy(env,config)
    assert policy.startswith(env.get_policy())
    assert policy.endswith('Respond in English using Latin script; keep all tool calls, arguments, and structured outputs in English exactly as specified.')
