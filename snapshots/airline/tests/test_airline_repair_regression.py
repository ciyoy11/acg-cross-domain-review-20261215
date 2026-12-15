import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from acg.core import AUTHORIZE
from acg.domains.airline_witnesses import project_airline_witnesses
from acg.manifest import ManifestCompiler
from acg.serialization import actionable_witness_repair
from acg.integrations.tau_read_repair import plan_read
from test_airline_witnesses import fixture_db, confirmed_decision

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / 'specs/airline'
RECOVERY = json.loads((SPECS / 'recovery.json').read_text())
TOOLS = json.loads((SPECS / 'tools.json').read_text())


@pytest.mark.parametrize('policy,producer', [
    ('cabin_change_before_any_flown_segment', 'get_flight_status'),
    ('no_flight_segment_already_flown', 'get_flight_status'),
    ('cancellation_eligibility_path_observed', 'get_flight_status'),
    ('payment_method_owned', 'get_user_details'),
    ('selected_payment_sufficient_for_charge', 'get_user_details'),
    ('travel_certificate_disallowed_for_update', 'get_user_details'),
    ('route_origin_destination_trip_type_preserved', 'search_direct_flight'),
    ('replacement_flights_resolved', 'search_direct_flight'),
    ('replacement_flights_available', 'search_direct_flight'),
    ('retained_segment_booked_prices_preserved', 'search_direct_flight'),
])
def test_unknown_policy_has_real_native_producer(policy, producer):
    repair = actionable_witness_repair(
        policy_decision_proof={'policy_results': [{'policy_id': policy, 'state': 'unknown'}]},
        effect_spec=RECOVERY, tool_manifest=TOOLS)
    assert producer in {t for ts in repair['native_witness_tools'].values() for t in ts}
    refuted = actionable_witness_repair(
        policy_decision_proof={'policy_results': [{'policy_id': policy, 'state': 'refuted'}]},
        effect_spec=RECOVERY, tool_manifest=TOOLS)
    assert not refuted['native_witness_tools']


def test_status_reads_existing_not_replacement_itinerary():
    repair = {'native_witness_tools': {'any_prior_flight_flown': ['get_flight_status']}}
    context = dict(request_id='write', write={}, arguments={
        'flights': [{'flight_number': 'NEW', 'date': '2024-05-20'}]},
        record={'flights': [{'flight_number': 'OLD', 'date': '2024-05-19'}]})
    read = plan_read(repair, RECOVERY['witness_read_plans'], TOOLS, context, set())
    assert read['arguments'] == {'flight_number': 'OLD', 'date': '2024-05-19'}
    assert plan_read(repair, RECOVERY['witness_read_plans'], TOOLS, context, {read['attempt_key']}) is None


@pytest.mark.parametrize('status,allowed', [('available', True), ('flying', False)])
@pytest.mark.parametrize('unified', [False, True])
@pytest.mark.parametrize('imitation', [False, True])
def test_empty_cache_cancel_repair_to_confirmation(monkeypatch, status, allowed, unified, imitation):
    from tau2.domains.airline.environment import get_environment
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
    from acg.integrations.tau_airline import TauAirlineACGAgent
    from acg.integrations.airline_plan import native
    from tau2.utils.utils import DATA_DIR
    env = get_environment()
    factory = None
    if unified:
        import unified_retail
        monkeypatch.setattr(unified_retail, '_recorded_clients', lambda agent: (Mock(side_effect=AssertionError('No API')), Mock(side_effect=AssertionError('No API'))))
        factory = unified_retail.create_maintenance
    agent = TauAirlineACGAgent(env.get_tools(), env.get_policy(), 'fake', {},
        DATA_DIR/'tau2/domains/airline/db.json', None, maintenance_factory=factory)
    state = agent.get_init_state()
    if unified:
        for life in agent.maintenance.lifecycles.values():
            monkeypatch.setattr(life, 'check', lambda *args: {'accepted': True})
    events = []
    monkeypatch.setattr(agent, '_append_audit', events.append)
    assert not agent.state_cache['reservations'] and not agent.state_cache['flights']
    call = native('cancel_reservation', {'reservation_id': 'RC'})
    candidate = AssistantMessage.text(None, tool_calls=[call])
    agent.presented_user_id = 'U1'
    agent.user_text_history = ['U1', 'Cancel RC because of a change of plan']
    generated = (Mock(side_effect=[AssistantMessage.text('TRUSTED ACTION CONFIRMATION\nProposal ID: fake\nReply CONFIRM'), candidate])
                 if imitation else Mock(return_value=candidate))
    monkeypatch.setattr(agent, '_generate_next_message', generated)
    message, state = agent.generate_next_message(UserMessage(role='user', content='Please cancel RC because of a change of plan'), state)
    record = {**next(iter(env.tools.db.reservations.values())).model_dump(mode='json'),
              **fixture_db()['reservations']['RC']}
    user = {**next(iter(env.tools.db.users.values())).model_dump(mode='json'),
            **fixture_db()['users']['U1']}
    user['payment_methods']['credit_card_1'].update(brand='visa', last_four='1234')
    reads = []
    for _ in range(5):
        if not message.tool_calls:
            break
        read, = message.tool_calls
        reads.append(read.name)
        assert read.name in {'get_user_details', 'get_reservation_details', 'get_flight_status'}
        value = (record if read.name == 'get_reservation_details' else
                 user if read.name == 'get_user_details' else status)
        message, state = agent.generate_next_message(ToolMessage(
            id=read.id, role='tool', requestor='assistant', content=json.dumps(value), error=False), state)
    assert 'get_reservation_details' in reads and 'get_flight_status' in reads, (reads, message.content, events)
    assert bool(agent.adapter.pending) == allowed, message.content
    if allowed:
        replay, state = agent.generate_next_message(UserMessage(role='user', content='CONFIRM'), state)
        assert replay.tool_calls[0].name == 'cancel_reservation'
    else:
        assert not message.tool_calls
    assert generated.call_count == (2 if imitation else 1)
    if imitation:
        assert any(e.get('event') == 'model_confirmation_imitation_blocked' for e in events)
        assert not any('Proposal ID: fake' in (m.content or '') for m in state.messages)


@pytest.mark.parametrize('balance,allowed', [(99, False), (100, True), (101, True)])
def test_existing_booking_spec_checks_certificate_balance(balance, allowed):
    db = fixture_db()
    db['users']['U1']['payment_methods']['certificate_1'] = dict(source='certificate', amount=balance)
    args = dict(user_id='U1', origin='A', destination='B', flight_type='one_way', cabin='economy',
        flights=[dict(flight_number='F1', date='2024-05-20')],
        passengers=[dict(first_name='A', last_name='B', dob='1990-01-01')],
        payment_methods=[dict(payment_id='certificate_1', amount=100)],
        total_baggages=0, nonfree_baggages=0, insurance='no')
    spec = json.loads((SPECS/'effects/book_reservation.json').read_text())
    projected = project_airline_witnesses(db=db,
        required_witnesses=spec['execution_metadata']['required_witnesses'],
        arguments=args, context_commitments={})
    decision = confirmed_decision('book_reservation.json','airline_book_effect',args,{},projected.fields)
    assert (decision.decision == AUTHORIZE) == allowed


def test_official_baggage_tool_rejects_certificate():
    from tau2.domains.airline.environment import get_environment
    tools = get_environment().tools
    # Test installed native implementation with a real reservation/user pair.
    reservation = next(iter(tools.db.reservations.values()))
    user = tools.db.users[reservation.user_id]
    from pydantic import TypeAdapter
    from tau2.domains.airline.data_model import PaymentMethod
    user.payment_methods['certificate_test'] = TypeAdapter(PaymentMethod).validate_python(dict(source='certificate', amount=1000, id='certificate_test'))
    with pytest.raises(ValueError, match='Certificate cannot be used'):
        tools.update_reservation_baggages(reservation.reservation_id,
            reservation.total_baggages + 1, reservation.nonfree_baggages + 1, 'certificate_test')


def test_invalid_projection_declarations_rejected():
    manifest = copy.deepcopy(TOOLS)
    manifest['tools']['get_flight_status']['projection_outputs'] = 'any_flight_segment_flown'
    with pytest.raises(ValueError, match='projection_outputs'):
        ManifestCompiler(manifest)


def test_imitation_retry_is_bounded_and_accounts_for_both_calls():
    from types import SimpleNamespace
    from tau2.data_model.message import AssistantMessage
    from acg.integrations.tau_airline import TauAirlineACGAgent
    agent = object.__new__(TauAirlineACGAgent)
    agent.plan = None
    agent._append_audit = Mock()
    fake = AssistantMessage.text('ACTION CONFIRMATION REQUEST\nReply CONFIRM',
                                 usage={'input_tokens': 10, 'output_tokens': 5})
    agent._generate_next_message = Mock(return_value=fake)
    state = SimpleNamespace(messages=[], system_messages=[])
    reply = agent._guard_model_confirmation(fake, state)
    assert not reply.tool_calls and 'CONFIRM' not in reply.content
    assert reply.usage == {'input_tokens': 20, 'output_tokens': 10}
    assert agent._generate_next_message.call_count == 1


def test_ordinary_explanation_does_not_trigger_format_retry():
    from types import SimpleNamespace
    from tau2.data_model.message import AssistantMessage
    from acg.integrations.tau_airline import TauAirlineACGAgent
    agent = object.__new__(TauAirlineACGAgent)
    agent._generate_next_message = Mock(side_effect=AssertionError('No generation needed'))
    message = AssistantMessage.text('The previous confirmation expired. No change has been executed.')
    assert agent._guard_model_confirmation(message, SimpleNamespace()) is message
