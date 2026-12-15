import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg.core import AuthorizationClosureEngine
from retail_task_maintenance import FullProposalModel
from original_acg_maintenance import OriginalACGMaintenance
from review_support import MAINTENANCE_UNAVAILABLE

ROOT = Path(__file__).resolve().parents[1]


def spec(name):
    return json.loads((ROOT/'specs/airline/effects'/f'{name}.json').read_text())


@pytest.mark.parametrize('conflict', [False, True])
def test_nested_source_links_preserved_and_conflicts_rejected(conflict):
    original = spec('update_reservation_flights')
    editable = {k: copy.deepcopy(original[k]) for k in ['derivations', 'effects']}
    editable['source_links'] = {'rule:seat_checks': ['policy']}
    proposal = dict(diagnosis='repair', spec=editable)
    if conflict:
        proposal['source_links'] = {'rule:seat_checks': ['not-a-source']}
    model = FullProposalModel(lambda _: {'proposal': copy.deepcopy(proposal)},
                              SimpleNamespace(engine=SimpleNamespace(spec=original)))
    result = model([{'role': 'system', 'content': 'test'}])['proposal']
    if conflict:
        assert 'conflicting' in result['_format_error']
        assert result['spec'] == editable
        assert 'edits' not in result
    else:
        assert '_format_error' not in result
        assert result['source_links'] == editable['source_links']
        assert len(result['edits']) == 2
        assert not any('source_links' in str(row['path']) for row in result['edits'])


def test_bad_metadata_error_keeps_full_candidate_for_correction():
    original = spec('book_reservation')
    candidate = copy.deepcopy(original)
    candidate['schema'] = 'wrong'
    model = FullProposalModel(lambda _: {'proposal': dict(diagnosis='repair', spec=candidate)},
                              SimpleNamespace(engine=SimpleNamespace(spec=original)))
    result = model([{'role':'system','content':'test'}])['proposal']
    assert 'immutable metadata' in result['_format_error']
    assert result['spec'] == candidate


def test_failed_rule_maintenance_is_not_a_user_clarification():
    obj = object.__new__(OriginalACGMaintenance)
    obj.jobs = {'book_reservation': {'reason': 'turn_limit'}}
    assert obj.format_customer_response('Ask the customer to clarify') == MAINTENANCE_UNAVAILABLE


def evaluate_rule(name, rule_id, values):
    full = spec(name)
    rule = next(row for row in full['derivations'] if row['id'] == rule_id)
    engine = AuthorizationClosureEngine({'derivations':[rule], 'effects':{}})
    for k,v in values.items():
        engine.commit_atom(k,v,kind='witness',evidence_ids=('test-receipt',),authorized=False)
    engine.derive_all()
    return engine.bindings[rule['output']].value


@pytest.mark.parametrize('retained,cabin_changed,expected', [(True,False,True),(False,False,False),(True,True,False)])
def test_no_inventory_needed_only_for_same_cabin_retained_segments(retained,cabin_changed,expected):
    row = dict(flight_number='F1',date='2024-05-20',status='delayed',available_seats={'economy':0})
    values = dict(resolved_candidate_flights=[row],
        old_flight_records=[dict(flight_number='F1' if retained else 'F2',date='2024-05-20')],
        cabin_changed=cabin_changed,cabin='economy',passenger_count=1)
    assert evaluate_rule('update_reservation_flights','seat_checks',values) == [expected]


@pytest.mark.parametrize('amounts,expected', [([80,80],False),([50,50],True),([40,50],True)])
def test_gift_card_sufficiency_aggregates_duplicate_allocations(amounts,expected):
    values = dict(user_payment_methods={'g':dict(source='gift_card',amount=100)},
        payment_allocation=[dict(payment_id='g',amount=n) for n in amounts])
    assert evaluate_rule('book_reservation','payment_balances',values) == [expected,expected]


def test_credit_card_does_not_need_a_balance_field():
    assert evaluate_rule('update_reservation_flights','charge_payment_sufficiency',
        dict(fare_delta=500,payment_source='credit_card',payment_method={'source':'credit_card'})) is True
