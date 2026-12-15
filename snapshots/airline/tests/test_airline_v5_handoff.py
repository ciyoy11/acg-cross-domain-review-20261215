import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.domains.airline.environment import get_environment
from tau2.utils.utils import DATA_DIR
from acg.integrations.airline_plan import AirlinePlan, native
from acg.integrations.tau_airline import TauAirlineACGAgent
from acg.integrations.tau_read_repair import plan_read


@pytest.fixture
def setup_agent():
    env = get_environment()
    agent = TauAirlineACGAgent(env.get_tools(), env.get_policy(), 'fake', {},
                              DATA_DIR/'tau2/domains/airline/db.json', None)
    state = agent.get_init_state()
    agent._generate_next_message = Mock(side_effect=AssertionError('No model calls'))
    return env, agent, state


def observe(env, agent, state, name, args):
    call = native(name, args)
    state.messages.append(AssistantMessage.text(None, tool_calls=[call]))
    response = env.get_response(call)
    assert not response.error
    agent._observe_tool(response, state)
    return response


@pytest.mark.parametrize('tool,invalidates_seats', [
    ('update_reservation_baggages', False), ('update_reservation_passengers', False),
    ('book_reservation', True), ('update_reservation_flights', True), ('cancel_reservation', True)])
def test_write_preserves_unmodified_flight_fields(setup_agent, tool, invalidates_seats):
    _, a, _ = setup_agent
    a.state_cache = dict(users={'u':{},'other':{}}, reservations={'r':dict(user_id='u',
        flights=[dict(flight_number='F',date='2024-05-20')])}, flights={
        'F':dict(origin='A',destination='B',dates={'2024-05-20':dict(status='available',
            prices={'economy':100},available_seats={'economy':4})})})
    old=copy.deepcopy(a.state_cache)
    a._invalidate_write_observations(native(tool, dict(user_id='u',reservation_id='r',
        flights=[dict(flight_number='F',date='2024-05-20')])), success=True)
    row=a.state_cache['flights']['F']['dates']['2024-05-20']
    assert row['status']=='available' and row['prices']=={'economy':100}
    assert ('available_seats' not in row)==invalidates_seats
    if not invalidates_seats: assert a.state_cache['flights']==old['flights']
    assert 'other' in a.state_cache['users']
    assert ('u' in a.state_cache['users'])==(tool=='update_reservation_passengers')


def test_search_pruning_rechecks_each_target_and_invalidated_inventory(setup_agent):
    _, a, _ = setup_agent
    date='2024-05-20'
    a.state_cache['flights']={'F':dict(origin='A',destination='B',dates={date:dict(
        status='available',prices={'economy':100},available_seats={'economy':2})})}
    call=native('book_reservation',dict(flights=[dict(flight_number='F',date=date),
        dict(flight_number='G',date='2024-05-21')]))
    query=dict(origin='A',destination='B',date=date)
    for tool in ('search_direct_flight','search_onestop_flight'):
        assert not a.repair_read_needed(call,tool,query)
        assert a.repair_read_needed(call,tool,dict(query,date='2024-05-21'))
    a.state_cache['flights']['F']['dates'][date].pop('available_seats')
    assert a.repair_read_needed(call,'search_direct_flight',query)
    assert not a.repair_read_needed(call,'get_flight_status',dict(flight_number='F',date=date))
    # Another unresolved segment on the same date must not disappear.
    call.arguments['flights'][1]['date']=date
    a.state_cache['flights']['F']['dates'][date]['available_seats']={'economy':2}
    assert a.repair_read_needed(call,'search_onestop_flight',query)


def test_pruning_hook_is_used_inside_candidate_enumeration(setup_agent):
    _, a, _ = setup_agent
    args=dict(origin='A',destination='B',flight_type='round_trip',flights=[
        dict(flight_number='F',date='2024-05-20'), dict(flight_number='G',date='2024-05-21')])
    a.state_cache['flights']['F']=dict(origin='A',destination='B',dates={'2024-05-20':dict(
        status='available',prices={},available_seats={})})
    call=native('book_reservation',args)
    ctx=dict(arguments=args,record={},identity='u',request_id='R',write={})
    repair={'native_witness_tools':{'resolved_candidate_flights':['search_direct_flight','search_onestop_flight']}}
    attempted=set(); reads=[]
    for _ in range(20):
        read=plan_read(repair,a.recovery_manifest['witness_read_plans'],a.tool_manifest.manifest,
            ctx,attempted,needed=lambda n,v:a.repair_read_needed(call,n,v))
        if read is None: break
        reads.append(read); attempted.add(read['attempt_key'])
    assert reads and all(r['arguments']['date']=='2024-05-21' for r in reads)
    assert any(r['arguments']['origin']=='B' for r in reads)


def test_ready_selection_uses_real_observations_and_preserves_blocked_action(setup_agent):
    env,a,state=setup_agent
    observe(env,a,state,'get_user_details',dict(user_id='omar_rossi_1241'))
    observe(env,a,state,'get_reservation_details',dict(reservation_id='FQ8APE'))
    observe(env,a,state,'search_onestop_flight',dict(origin='EWR',destination='ORD',date='2024-05-25'))
    a.plan=AirlinePlan(a); p=a.plan; p.paused=False
    p.seen={('reservation_id','FQ8APE'),('user_id','omar_rossi_1241')}
    bag=native('update_reservation_baggages',dict(reservation_id='FQ8APE',total_baggages=3,
        nonfree_baggages=0,payment_id='gift_card_8190333'))
    upgrade=native('update_reservation_flights',dict(reservation_id='FQ8APE',cabin='economy',
        flights=[dict(flight_number='HAT056',date='2024-05-25'),dict(flight_number='HAT138',date='2024-05-25')],
        payment_id='gift_card_8190333'))
    p.pending={bag.id:bag,upgrade.id:upgrade};p.priorities[bag.id]=0
    chosen,_=p.next_action()
    assert chosen.name=='update_reservation_flights' and bag.id in p.pending
    assert p.planner._probes[bag.id].policy_states['baggage_allowance_consistent']=='refuted'
    p.inflight=None; p.suspended.add(upgrade.id)
    paused,advice=p.next_action()
    assert paused is None and len(p.planner.obligations)==2
    assert upgrade.id in advice['paused']
    p.suspended.clear(); p.paused=False
    chosen,_=p.next_action()
    assert chosen.name=='update_reservation_flights'
    # Checking readiness creates no approval; the regular mediator still asks.
    form,state=a._mediate_candidate(AssistantMessage.text(None,tool_calls=[chosen]),state)
    assert not form.tool_calls and a.adapter.pending is not None
    replay,state=a.generate_next_message(UserMessage(role='user',content='CONFIRM'),state)
    assert replay.tool_calls[0].name=='update_reservation_flights'
    result=env.get_response(replay.tool_calls[0]); assert not result.error
    p.observe(replay.tool_calls[0],None,False)
    a._observe_tool(result,state)
    # Replenish only the user receipt invalidated by the real payment.
    observe(env,a,state,'get_user_details',dict(user_id='omar_rossi_1241'))
    p.seen.add(('user_id','omar_rossi_1241'));p.paused=False;p.inflight=None
    chosen,_=p.next_action()
    assert chosen.name=='update_reservation_baggages'


def test_plan_pause_resume_priority_are_atomic_and_do_not_cancel():
    a=SimpleNamespace(tools=[],mutating_tool_names={'change'},maintenance=SimpleNamespace(
        before_candidate=lambda *args,**kwargs:None),_append_audit=Mock())
    p=AirlinePlan(a);p.schemas={'change':{'type':'object','properties':{'id':{'type':'string'}},'required':['id']}}
    one=native('change',{'id':'one'});two=native('change',{'id':'two'})
    p.pending={one.id:one,two.id:two};p.next_action=Mock(return_value=(None,{}))
    p.submit([{'action_id':one.id,'paused':True},{'action_id':two.id,'priority':0}],None)
    assert len(p.pending)==2 and p.suspended=={one.id} and p.priorities[two.id]==0
    assert p.before_write([one]) and len(p.pending)==2
    with pytest.raises(ValueError):
        p.submit([{'action_id':one.id,'paused':False},{'action_id':two.id,'priority':-1}],None)
    assert p.suspended=={one.id}
    p.submit([{'action_id':one.id,'paused':False}],None)
    assert not p.suspended and len(p.pending)==2


@pytest.mark.parametrize('text', ['Whenever ready, reply CONFIRM.', 'Respond with CONFIRM to proceed.',
    'Please send **CONFIRM**.', 'Type exactly CONFIRM.', 'TRUSTED ACTION CONFIRMATION'])
def test_plain_confirmation_invitation_goes_back_through_mediator(setup_agent,text):
    _,a,state=setup_agent
    write=native('update_reservation_passengers',dict(reservation_id='R',passengers=[]))
    a._generate_next_message=Mock(return_value=AssistantMessage.text(None,tool_calls=[write]))
    reply=a._guard_model_confirmation(AssistantMessage.text(text),state)
    assert reply.tool_calls==[write] and a.adapter.pending is None
    assert 'did not create a proposal' in a._generate_next_message.call_args.args[0].content


def test_repeated_plain_confirmation_invitation_is_bounded(setup_agent):
    _,a,state=setup_agent
    a._generate_next_message=Mock(return_value=AssistantMessage.text('Reply CONFIRM'))
    reply=a._guard_model_confirmation(AssistantMessage.text('Reply CONFIRM'),state)
    assert not reply.tool_calls and 'Reply CONFIRM' not in reply.content
    assert a._generate_next_message.call_count==1 and a.adapter.pending is None


def test_clarification_requires_new_real_proposal_then_executes(setup_agent):
    env,a,state=setup_agent
    observe(env,a,state,'get_user_details',dict(user_id='omar_rossi_1241'))
    observe(env,a,state,'get_reservation_details',dict(reservation_id='FQ8APE'))
    args=dict(reservation_id='FQ8APE',passengers=[dict(first_name='Omar',last_name='Rossi',dob='1970-06-06')])
    candidate=AssistantMessage.text(None,tool_calls=[native('update_reservation_passengers',args)])
    form,state=a._mediate_candidate(candidate,state)
    first=a.adapter.pending.proposal_id
    question=UserMessage(role='user',content='Is that the passenger from my profile?')
    assert a._try_confirmation(question,state) is None
    assert a.adapter.pending is None and not a.executed_by_call_id
    state.messages.append(question)
    a._generate_next_message=Mock(return_value=candidate)
    corrected=a._guard_model_confirmation(AssistantMessage.text('Yes. Reply CONFIRM.'),state)
    form,state=a._mediate_candidate(corrected,state)
    assert a.adapter.pending.proposal_id!=first and not form.tool_calls
    replay,state=a.generate_next_message(UserMessage(role='user',content='CONFIRM'),state)
    assert replay.tool_calls[0].arguments==args
    assert not env.get_response(replay.tool_calls[0]).error
