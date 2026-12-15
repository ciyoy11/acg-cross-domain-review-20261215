import copy
import json
from pathlib import Path

from expression_display import render_expression, render_specification
from review_support import ReviewCache

ROOT = Path(__file__).resolve().parents[1]


def test_flat_or_and_nested_and_remain_different():
    a,b,c = ({'atom': name} for name in ['a','b','c'])
    flat = {'op':'or','args':[a,b,c]}
    nested = {'op':'or','args':[a,{'op':'and','args':[b,c]}]}
    assert render_expression(flat) == '(atom["a"] OR atom["b"] OR atom["c"])'
    assert render_expression(nested) == '(atom["a"] OR (atom["b"] AND atom["c"]))'


def test_real_credit_card_expression_has_three_flat_alternatives():
    spec = json.loads((ROOT/'specs/airline/effects/update_reservation_flights.json').read_text())
    original = copy.deepcopy(spec)
    row = next(r for r in render_specification(spec) if r['id']=='rule:charge_payment_sufficiency')
    assert row['expression'].count(' OR ') == 2
    assert ' AND ' not in row['expression']
    assert spec == original


def test_unknown_expression_is_not_silently_reinterpreted():
    node = {'op':'unknown','special':{'x':1}}
    assert render_expression(node).startswith('AST(')
    assert 'special' in render_expression(node)


def test_review_cache_reused_only_under_matching_settings(tmp_path, monkeypatch):
    monkeypatch.setenv('ACG_REVIEW_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('MODEL_MAX_OUTPUT','32000')
    payload = {'spec':{'and':'unchanged'}}
    ReviewCache().put(payload, {'accepted':True,'findings':[]})
    assert ReviewCache().get(payload)['accepted'] is True
    assert ReviewCache().get({'spec':{'and':'changed'}}) is None
    monkeypatch.setenv('MODEL_MAX_OUTPUT','16000')
    assert ReviewCache().get(payload) is None


def test_failed_review_cannot_prime_approved_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('ACG_REVIEW_CACHE_DIR', str(tmp_path))
    cache = ReviewCache()
    cache.put({'spec':1}, {'accepted':False,'findings':['defect']})
    assert ReviewCache().get({'spec':1}) is None
