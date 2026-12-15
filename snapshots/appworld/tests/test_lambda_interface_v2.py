import copy
import json
import pytest
from tests.test_lambda_repair_closure import collection_fixture
from tests.test_domain_lambda import sources, links, accepted_review, query
from domain_lambda import ExecutableRevision
from guided_revision import ReviewFormatError
from acg.executable_spec import validate_bundle
from acg.core import AuthorizationClosureEngine, REFUTED, BLOCK


def builder():
    b,c=collection_fixture()
    return b,c,ExecutableRevision(b,sources(c),links(b),c,b['tool_name'],accepted_review)


def test_id_patch_preserves_unedited_sources_and_requires_changed_sources():
    b,c,x=builder(); rule=copy.deepcopy(b['spec']['effects']['change']['policies'][0])
    rule['expression']={'op':'eq','args':[{'atom':'owner'},{'atom':'current_user'}]}
    p={'diagnosis':'repair','evidence':['policy'],'bundle_patch':{'spec':{'effects':{'change':{'policies':{'by_id':[
        {'op':'replace','id':rule['id'],'value':rule}]}}}}}}
    with pytest.raises(ValueError,match='source_links'):x.submit(p,0)
    assert x.bundle==b
    p['source_links']={'policy:change:owner':['policy'],'effect:change':['policy']}
    assert x.submit(p,0)['applied']
    assert x.links['rule:address_change']==links(b)['rule:address_change']


def test_id_patch_unknown_duplicate_and_dangling_rejected_atomically():
    b,c,x=builder()
    for edits in ([{'op':'remove','id':'missing'}],
                  [{'op':'remove','id':'address_change'},{'op':'remove','id':'address_change'}]):
        with pytest.raises(ValueError):x.submit({'diagnosis':'repair','evidence':['policy'],
            'bundle_patch':{'spec':{'derivations':{'by_id':edits}}}},0)
        assert x.bundle==b
    r=x.submit({'diagnosis':'repair','evidence':['policy'],
        'bundle_patch':{'spec':{'derivations':{'by_id':[{'op':'remove','id':'address_change'}]}}}},0)
    assert not r['accepted'] and x.bundle==b


def test_closed_return_field_checked_through_derived_array_open_and_union_unknown():
    b,c,x=builder()
    b['spec']['derivations'].insert(0,{'id':'bad','output':'bad','expression':{'op':'pluck','args':[{'atom':'items'},{'const':'product_id'}]}})
    c['read_item']['returns']['additionalProperties']=False
    assert 'product_id' in str(validate_bundle(b,c)['findings'])
    c['read_item']['returns']['additionalProperties']=True
    assert validate_bundle(b,c)['accepted']
    c['read_item']['returns']={'anyOf':[{'type':'object','additionalProperties':False},{'type':'object'}]}
    assert validate_bundle(b,c)['accepted']


def test_reviewer_format_retry_is_local_and_exhaustion_distinct():
    b,c,x=builder();calls=[]
    def review(ms):
        calls.append(ms)
        if len(calls)==1:return {'accepted':'yes'}
        return {'accepted':True,'findings':[],'covered_sources':list(sources(c))}
    x.reviewer=review
    assert x.review(b,links(b))['accepted'] and len(calls)==2
    x.review_cache.clear();calls.clear();x.reviewer=lambda ms: calls.append(ms) or {}
    with pytest.raises(ReviewFormatError):x.review(b,links(b))
    assert len(calls)==2


def test_one_exhaustion_recovery_uses_complete_draft():
    from unittest.mock import patch
    import reliable_model as r
    b,c,x=builder();client=r.RecordedModel()
    truncated=('DO NOT FEED THIS BACK',{'_finish_reason':'length'},0,'test')
    with patch.object(r.pilot,'ask_model',return_value=truncated) as api:
        result=x.construct({},client)
    assert api.call_count==2 and result['result']['reason']=='model_call_failed'
    retry=api.call_args_list[1].args[0]
    assert json.loads(retry[-1]['content'])['draft']==b
    assert 'DO NOT FEED THIS BACK' not in json.dumps(retry)
    assert x.bundle==b


@pytest.mark.parametrize('left,right', [([],[]),(['b','a','b'],[2,1,2])])
def test_pairing_preserves_multiplicity_and_map_list(left,right):
    e=AuthorizationClosureEngine({'derivations':[],'effects':{}})
    ev=lambda op,*a:e._eval({'op':op,'args':[{'const':x} for x in a]})
    r=ev('zip_records',left,right,'old','new')
    assert len(r)==len(left)
    assert sorted((x['old'],x['new']) for x in r)==sorted(zip(left,right))
    assert ev('map_list',{'b':2,'a':1},left)==right
    assert ev('multiset_within',left,left)
    if left:assert not ev('multiset_within',left,list(set(left)))
    assert ev('paired_nested_lookup',{},[], 'm',[], 'v')==[]
    with pytest.raises(ValueError):ev('zip_records',[1],[],'a','b')
    with pytest.raises(ValueError):ev('paired_nested_lookup',{},[1],'m',[],'v')


def test_false_policy_blocks_even_if_pair_derivation_is_undefined():
    e=AuthorizationClosureEngine({'derivations':[{'id':'z','output':'z','expression':
        {'op':'zip_records','args':[{'atom':'a'},{'atom':'b'},{'const':'a'},{'const':'b'}]}}],
        'effects':{'x':{'argument_bindings':{},'proof_atoms':[],'policies':[{'id':'length','expression':
        {'op':'eq','args':[{'op':'len','args':[{'atom':'a'}]},{'op':'len','args':[{'atom':'b'}]}]}}]}}})
    e.ingest_event({'event_type':'witness','fields':{'a':[1],'b':[]},'evidence_ids':['test']})
    decision,results=e._evaluate_policies(e.spec['effects']['x'],{})
    assert decision.decision==BLOCK
