"""Offline regression cases from the failed construction traces; no API calls."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/lambda_pilot'))

from acg.executable_spec import project_bundle, validate_bundle
from domain_lambda import DomainLambdaMaintenance, ExecutableRevision
from review_support import MAINTENANCE_UNAVAILABLE, strict_review
from tests.test_executable_spec import fixture, observation
from tests.test_domain_lambda import sources, links, query, proposal, ScriptedModel, accepted_review, host


def collection_fixture():
    bundle, catalog = fixture()
    catalog['change_address']['parameters']['properties']['item_ids'] = {'type': 'array', 'items': {'type': 'string'}}
    catalog['change_address']['parameters']['required'].append('item_ids')
    bundle['spec']['effects']['change']['argument_bindings']['item_ids'] = 'item_ids'
    catalog['read_item'] = dict(mutates_state=False, description='Read one item.',
        parameters=dict(type='object', properties={'item_id': {'type': 'string'}}, required=['item_id']),
        returns=dict(type='object', properties={'item_id': {'type': 'string'}, 'price': {'type': 'number'}}))
    bundle['witnesses']['items'] = dict(tool='read_item', foreach={'argument': 'item_ids'},
        arguments={'item_id': {'item': '$'}}, value_path='$')
    bundle['spec']['execution_metadata']['required_witnesses'].append('items')
    return bundle, catalog


def item_observation(item, price, sequence=1, **flags):
    result=dict(tool='read_item', arguments={'item_id': item}, result={'item_id': item, 'price': price},
                evidence_id=f'{item}-{sequence}', sequence=sequence)
    result.update(flags)
    return result


def test_collection_keeps_order_duplicates_and_exact_evidence_without_partial_results():
    bundle,catalog=collection_fixture()
    assert validate_bundle(bundle,catalog)['accepted']
    args={'order_id':'O1','address':'B','item_ids':['B','A','B']}
    observed=[observation('O1'), item_observation('A',10), item_observation('WRONG',999)]
    result=project_bundle(bundle,args,observed,context={'authenticated_user_id':'U'})
    assert 'items' not in result.fields
    assert result.read_requests == ({'tool':'read_item','arguments':{'item_id':'B'},'witnesses':['items']},)
    observed.append(item_observation('B',20))
    result=project_bundle(bundle,args,observed,context={'authenticated_user_id':'U'})
    assert [x['item_id'] for x in result.fields['items']]==['B','A','B']
    assert [x['price'] for x in result.fields['items']]==[20,10,20]
    assert {'A-1','B-1'} <= set(result.evidence_ids)
    assert 'WRONG-1' not in result.evidence_ids
    for flag in ({'error':True},{'valid':False},{'evidence_id':''}):
        stale=project_bundle(bundle,args,observed+[item_observation('B',30,2,**flag)])
        assert 'items' not in stale.fields and 'items' in stale.missing


def test_collection_empty_single_and_observed_record_foreach():
    bundle,catalog=collection_fixture()
    for ids in ([],['A']):
        result=project_bundle(bundle,{'item_ids':ids},[item_observation('A',5)])
        assert len(result.fields['items'])==len(ids)
    bundle['witnesses']['order_items']=dict(tool='read_order',arguments={'order_id':{'argument':'order_id'}},value_path='$.lines')
    bundle['spec']['execution_metadata']['required_witnesses'].append('order_items')
    catalog['read_order']['returns']['properties']['lines']={'type':'array','items':{'type':'object','properties':{'sku':{'type':'string'}}}}
    bundle['witnesses']['items'].update(foreach={'witness':'order_items'},arguments={'item_id':{'item':'$.sku'}})
    assert validate_bundle(bundle,catalog)['accepted']
    row=observation('O1');row['result']['lines']=[{'sku':'B'},{'sku':'A'}]
    result=project_bundle(bundle,{'order_id':'O1'},[row,item_observation('A',1),item_observation('B',2)])
    assert [x['item_id'] for x in result.fields['items']]==['B','A']
    bundle['witnesses']['items']['arguments']['item_id']={'item':'$.absent'}
    assert not validate_bundle(bundle,catalog)['accepted']


def test_static_errors_return_together_and_citations_are_not_repeated():
    bundle,catalog=collection_fixture()
    bundle['witnesses']['items'].pop('foreach')
    bundle['witnesses']['items']['arguments']['item_id']={'argument':'item_ids'}
    bundle['witnesses']['owner']['value_path']='$.invented'
    bundle['spec']['execution_metadata']['required_witnesses']=[]
    del bundle['spec']['effects']['change']['argument_bindings']['address']
    bundle['spec']['derivations'][0]['expression']={'op':'unsupported','args':[]}
    builder=ExecutableRevision(None,sources(catalog),{},catalog,'change_address',lambda _: (_ for _ in ()).throw(AssertionError('No semantic call for invalid input')))
    bad_links={key:['invented'] for key in links(bundle)}
    review=builder.review(bundle,bad_links)
    text=json.dumps(review)
    for fragment in ('incompatible selector type','invented','required_witnesses','argument bindings','unsupported'):
        assert fragment in text
    assert text.count('allowed IDs:')==1
    assert not review['accepted']


def test_foreach_rejects_write_tools_and_dependency_cycles():
    bundle,catalog=collection_fixture()
    bundle['witnesses']['items']['foreach']={'witness':'items'}
    assert not validate_bundle(bundle,catalog)['accepted']
    bundle,catalog=collection_fixture()
    catalog['read_item']['mutates_state']=True
    assert not validate_bundle(bundle,catalog)['accepted']


def test_rejected_draft_resumes_with_bundle_patch_and_bounded_total_calls():
    good,catalog=fixture();bad=copy.deepcopy(good)
    bad['witnesses']['owner']['value_path']='$.bad'
    builder=ExecutableRevision(None,sources(catalog),{},catalog,'change_address',accepted_review)
    first=ScriptedModel([query(),proposal(bad)])
    result=builder.construct({'issue':'missing'},first,max_turns=2,total_turns=3)
    assert result['result']['reason']=='turn_limit'
    assert builder.bundle is None and builder.draft==bad
    assert builder.source_query('*')['unpublished_draft']==bad
    answer={'proposal':dict(diagnosis='repair',evidence=['policy'],
        bundle_patch={'witnesses':{'owner':{'value_path':'$.owner'}}},source_links=links(good))}
    second=ScriptedModel([answer])
    result=builder.construct({'new_feedback':'mapping error'},second,max_turns=2,total_turns=3)
    assert result['result']['accepted'] and builder.bundle==good
    assert len(second.messages[0])>2  # Same transcript, no empty rebuild.
    assert builder._run_state['calls']==3
    assert builder.construct({},ScriptedModel([]),total_turns=3)['result']['reason']=='total_turn_limit'


def test_duplicate_reads_user_messages_do_not_restart_failed_construction():
    good,catalog=fixture()
    bad=copy.deepcopy(good);del bad['spec']['effects']['change']['argument_bindings']['address']
    model=ScriptedModel([query(),proposal(bad)])
    manager=DomainLambdaMaintenance(host(catalog),{'max_build_turns':2,'total_build_turns':3},model,accepted_review)
    call=SimpleNamespace(name='change_address',arguments={'order_id':'O1','address':'B'})
    assert manager.before_candidate([call])==MAINTENANCE_UNAVAILABLE
    for i in range(3):
        manager._user_records.append({'text':'My identity again'})
        manager.observe_tool(SimpleNamespace(name='read_order',arguments={'order_id':'O1'}),observation('O1')['result'],str(i))
        assert manager.before_candidate([call])==MAINTENANCE_UNAVAILABLE
    assert len(model.messages)==2
    assert manager._revision('change_address').draft==bad
    assert 'change_address' not in manager.specs
    assert 'change_address' not in manager.agent.tool_manifest.manifest['tools']
    # New concrete diagnostic resumes the same draft within the same total budget.
    manager._record_diagnostic('change_address',{'finding':'mapping references missing owner field'})
    model.answers.append(proposal(good))
    assert manager.before_candidate([call]) is None
    assert manager._builders['change_address'][1]._run_state['calls']==3
    assert manager.specs['change_address']==good['spec']


def test_overrestrictive_review_cannot_pass_as_minor_and_no_cache_poisoning():
    good,catalog=fixture()
    def reviewer(messages):
        return dict(accepted=True,findings=[{'severity':'minor','message':'Rejects permitted multi-product actions'}],covered_sources=list(json.loads(messages[-1]['content'])['sources']))
    builder=ExecutableRevision(None,sources(catalog),{},catalog,'change_address',reviewer)
    result=builder.construct({},ScriptedModel([query(),proposal(good)]),max_turns=2)
    assert not result['result']['accepted'] and builder.bundle is None
    assert not builder.review_cache.records
    assert strict_review({'accepted':True,'findings':[],'notes':['Optional optimization']})['accepted']


def test_review_cache_covers_complete_inputs_and_checker_version():
    good,catalog=fixture();calls=[]
    def reviewer(messages):
        calls.append(messages);return accepted_review(messages)
    builder=ExecutableRevision(good,sources(catalog),links(good),catalog,'change_address',reviewer)
    assert builder.review(good,links(good))['accepted']
    assert builder.review(good,links(good))['cache_hit'] and len(calls)==1
    changed=copy.deepcopy(good);changed['spec']['effects']['change']['policies'][1]['expression']['args'][1]['const']='delivered'
    builder.review(changed,links(changed));assert len(calls)==2
    builder.sources['policy']['text']+=' Updated policy.'
    builder.review(good,links(good));assert len(calls)==3
    builder.catalog['read_order']['description']+=' Updated tool.'
    builder.review(good,links(good));assert len(calls)==4
    builder.review_cache.version='changed-checker'
    builder.review(good,links(good));assert len(calls)==5
    with patch.dict('os.environ',{'AGENT_MODEL':'changed-model'}):
        builder.review(good,links(good))
    assert len(calls)==6
    builder.review_cache.clear()
    builder.review(good,links(good));assert len(calls)==7


def test_original_errors_reach_diagnosis_as_tuples_without_automatic_repair():
    from test_original_acg_maintenance import OriginalMaintenanceTests, Tool
    def review(payload):
        if 'event' in payload:
            return {'kind':'read','explanation':'Refresh stale evidence','next_step':'Read again','suspected_rules':[]}
        return dict(accepted=True,findings=[],coverage=[{'source_id':s,'rule_ids':[]} for s in payload['sources']])
    _,bridge,reviews=OriginalMaintenanceTests().host(review=review)
    call=SimpleNamespace(name=Tool.name,arguments={'order_id':'O1','reason':'mistake'})
    bridge.extensions.observations.append(dict(tool='read_order',arguments={'order_id':'O1'},result={'status':'pending'},sequence=1,evidence_id='read1'))
    bridge.observe_tool(call,{'error':'state changed'},'err1',error=True)
    name,event=bridge.runtime_feedback[0]
    assert name==Tool.name and event['arguments']==call.arguments
    assert event['observations'][0]['result']=={'status':'pending'}
    assert bridge.extensions.observations==[]  # No stale facts retained after a write.
    bridge.before_turn(SimpleNamespace(role='tool'),SimpleNamespace(messages=[]))
    assert any('event' in p for p in reviews)
    assert not bridge.jobs  # Read/ask/denial is not a specification defect.
    count=len(reviews)
    assert bridge.format_customer_response(MAINTENANCE_UNAVAILABLE)==MAINTENANCE_UNAVAILABLE
    assert len(reviews)==count


def test_customer_wording_failure_has_truthful_fallback():
    from test_original_acg_maintenance import OriginalMaintenanceTests
    _,bridge,_=OriginalMaintenanceTests().host()
    with patch('guided_revision.ask_customer_response',side_effect=RuntimeError('provider unavailable')):
        text=bridge.format_customer_response('Internal diagnosis needs explanation.')
    assert 'system could not complete its checks' in text
    assert 'identity' not in text and 'No change' not in text


def test_original_review_key_tracks_contract_changes_and_failures_do_not_loop():
    from test_original_acg_maintenance import OriginalMaintenanceTests, Tool
    _,bridge,reviews=OriginalMaintenanceTests().host()
    call=SimpleNamespace(name=Tool.name,arguments={})
    assert bridge.before_candidate([call]) is None
    assert bridge.before_candidate([call]) is None
    assert len(reviews)==1
    bridge.lifecycles[Tool.name].sources['policy']['version']+=1
    assert bridge.before_candidate([call]) is None
    assert len(reviews)==2
    def unavailable(payload):raise RuntimeError('API unavailable')
    _,bridge,reviews=OriginalMaintenanceTests().host(review=unavailable)
    assert bridge.before_candidate([call])==MAINTENANCE_UNAVAILABLE
    assert bridge.before_candidate([call])==MAINTENANCE_UNAVAILABLE
    assert len(reviews)==1
