"""Recorded failures and legitimate refusals; offline, no model/API calls."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from acg.core import AuthorizationClosureEngine, BLOCK
from acg.executable_spec import _check_expression_fields, validate_bundle
from tests.test_executable_spec import fixture, observation
from tests.test_domain_lambda import sources, links, accepted_review
from domain_lambda import DomainLambdaMaintenance, ExecutableRevision
import reliable_model as rm

CASES = json.loads((Path(__file__).parent/'fixtures/lambda_structure_recorded.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('name,expected',[
    ('input_10_15_enhanced','filter_eq(item_id): structural type mismatch'),
    ('input_10_20_enhanced',"repeats projected field 'variants'")])
def test_recorded_bad_bundle_rejected_before_model_review(name,expected):
    c=CASES[name]
    verdict=validate_bundle(c['bundle'],c['catalog'])
    assert not verdict['accepted'] and expected in str(verdict['findings'])
    # Runtime false-policy diagnosis uses exactly the same checker, scoped to
    # this policy and its ancestors, including forward-listed derivations.
    policies=next(iter(c['bundle']['spec']['effects'].values()))['policies']
    root=next(p['expression'] for p in policies if p['id']=='SAME_PRODUCT_TYPE')
    with pytest.raises(ValueError,match='structural type mismatch|repeats projected field'):
        _check_expression_fields(c['bundle'],c['catalog'],roots=[root])
    reversed_bundle=copy.deepcopy(c['bundle'])
    reversed_bundle['spec']['derivations'].reverse()
    with pytest.raises(ValueError,match='structural type mismatch|repeats projected field'):
        _check_expression_fields(reversed_bundle,c['catalog'],roots=[root])
    m=manager_for(c['catalog'],c['observations'])
    m.agent.presented_user_id=c['authenticated_user_id']
    findings=m._runtime_findings(c['bundle']['tool_name'],c['bundle'],c['arguments'])
    assert expected in str(findings)


@pytest.mark.parametrize('name',['input_10_15_enhanced','input_10_20_enhanced'])
def test_corrected_recorded_structure_is_not_rejected(name):
    c=CASES[name];b=copy.deepcopy(c['bundle'])
    if name=='input_10_15_enhanced':
        r=next(r for r in b['spec']['derivations'] if r['id']=='RULE_ITEM_VARIANTS_PAIRS')
        r['expression']['args'][0]={'op':'pluck','args':[{'atom':'ORDER_ITEMS'},{'const':'item_id'}]}
    else:
        r=next(r for r in b['spec']['derivations'] if r['id']=='SAME_PRODUCT')
        r['expression']={'op':'map_records','var':'pair','rows':{'op':'zip_records','args':[
            {'atom':'OLD_PRODUCT_IDS'},{'atom':'new_item_ids'},{'const':'product'},{'const':'replacement'}]},
            'template':{'op':'in','args':[
                {'op':'map_get','args':[{'local':'pair'},{'const':'replacement'}]},
                {'op':'keys','args':[{'op':'map_get','args':[{'atom':'PRODUCT_VARIANTS_INDEX'},
                    {'op':'map_get','args':[{'local':'pair'},{'const':'product'}]}]}]}]}}
    assert validate_bundle(b,c['catalog'])['accepted']
    m=manager_for(c['catalog'],c['observations']);m.agent.presented_user_id=c['authenticated_user_id']
    assert m._runtime_findings(b['tool_name'],b,c['arguments'])==[]


def test_recorded_bad_patch_reports_path_and_keeps_complete_draft():
    c=CASES['input_04_1_enhanced']
    x=ExecutableRevision(c['bundle'],c['sources'],c['source_links'],c['catalog'],
                         c['bundle']['tool_name'],lambda _:pytest.fail('must not call reviewer'))
    before=copy.deepcopy(x.draft);before_links=copy.deepcopy(x.draft_links)
    with pytest.raises(ValueError,match=r'bundle_patch.spec.derivations.*not a list containing by_id'):
        x.submit(c['bad_patch'],0)
    assert x.draft==before and x.draft_links==before_links and x.bundle==before


def manager_for(catalog,observations):
    m=object.__new__(DomainLambdaMaintenance)
    m.catalog=catalog;m.observations=observations
    m.agent=SimpleNamespace(presented_user_id='U')
    m._values_for=lambda *args:{}
    return m


@pytest.mark.parametrize('kind',['permission','missing_product','condition','missing_middle'])
def test_legitimate_false_remains_block_without_repair(kind):
    b,c=fixture();obs=observation('O1')
    if kind=='permission':obs['result']['owner']='OTHER'
    elif kind=='condition':obs['result']['status']='delivered'
    else:
        expr=({'op':'in','args':[{'const':'wanted'},{'const':['other']}]}
              if kind=='missing_product' else {'op':'paired_nested_contains','args':[
                  {'const':{'u':{'other':{}}}},{'const':['u']},{'const':'permissions'},{'const':['write']}]})
        if kind=='missing_middle':expr={'op':'all','args':[expr]}
        b['spec']['effects']['change']['policies'].insert(0,{'id':'availability','expression':expr})
    args={'order_id':'O1','address':'B'}
    m=manager_for(c,[obs]);assert m._runtime_findings('change_address',b,args)==[]
    e=AuthorizationClosureEngine(b['spec'])
    e.ingest_event({'event_type':'witness','fields':dict(args,current_user='U',owner=obs['result']['owner'],
        status=obs['result']['status'],old_address='A'),'evidence_ids':['observed']})
    decision,_=e._evaluate_policies(e.spec['effects']['change'],args)
    assert decision.decision==BLOCK


def test_runtime_false_type_error_is_diagnosed_without_grant():
    b,c=fixture();b['witnesses']['owner']['value_path']='$'
    m=manager_for(c,[observation('O1')]);args={'order_id':'O1','address':'B'}
    findings=m._runtime_findings('change_address',b,args)
    assert len(findings)==1 and 'structural type mismatch' in findings[0]
    # Unrelated bad computation must not turn a normal ownership refusal into repair.
    b,c=fixture();b['spec']['derivations'].append({'id':'unrelated','output':'unused','expression':
        {'op':'eq','args':[{'const':{}},{'const':'x'}]}})
    m=manager_for(c,[observation('O1',owner='OTHER')])
    assert m._runtime_findings('change_address',b,args)==[]


def test_unknown_schema_does_not_invent_a_type_error():
    b,c=fixture();b['witnesses']['owner']['value_path']='$';c['read_order']['returns']={}
    assert validate_bundle(b,c)['accepted']


def test_truncation_budget_shared_with_reviewer_and_persists_across_resume():
    b,c=fixture();x=ExecutableRevision(b,sources(c),links(b),c,b['tool_name'],accepted_review)
    client=rm.RecordedModel(role='proposer');reviewer=rm.RecordedModel(role='reviewer')
    partial=('AUDIT_ONLY_PARTIAL',{'_finish_reason':'length'},0,'fake')
    complete=(json.dumps({'queries':[{'tool':'sources','target':'*'},{'tool':'upstream','target':'*'},
                                   {'tool':'downstream','target':'*'}]}),{'_finish_reason':'stop'},0,'fake')
    with patch.object(rm.pilot,'ask_model',side_effect=[partial,complete]) as api:
        x.construct({},client,max_turns=1)
        assert api.call_count==2
        assert 'AUDIT_ONLY_PARTIAL' not in json.dumps(api.call_args_list[1].args[0])
        assert client.calls[0]['response']=='AUDIT_ONLY_PARTIAL'
    # A different client, in the same resumed construction, gets no new recovery.
    with patch.object(rm.pilot,'ask_model',return_value=partial) as api:
        result=x.construct({},reviewer,max_turns=1)
        assert api.call_count==1 and result['result']['error_type']=='OutputTruncated'
    assert x.bundle==b


@pytest.mark.parametrize('content',[None,'{"complete_but_truncated":true}'])
def test_both_truncation_kinds_have_two_actual_attempts_at_most(content):
    row=(content,{'_finish_reason':'max_tokens','completion_tokens_details':{'reasoning_tokens':1}},0,'fake')
    client=rm.RecordedModel()
    with patch.object(rm.pilot,'ask_model',return_value=row) as api:
        with pytest.raises(rm.OutputTruncated):client([{'role':'user','content':'request'}])
        assert api.call_count==2
        assert all(m.get('content')!=content for m in api.call_args_list[1].args[0])
