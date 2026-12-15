import copy
import json
import pytest
import jsonschema
from test_tau_oneshot_plan import make_agent, observe
from acg.integrations.tau_oneshot_plan import generate_oneshot
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage


def scope_request():
    return {'actions': [{'tool':'modify_pending_order_items', 'known_args':{},
                         'scope':'all_pending_orders','conditional':True}]}


@pytest.mark.parametrize('matching_count',[0,1,2])
def test_one_collection_can_expand_to_zero_one_or_many(tmp_path,matching_count):
    a,db=make_agent(tmp_path)
    for i,oid in enumerate(['#W1','#W2']):
        db['orders'][oid]['status']='pending' if i<matching_count else 'delivered'
    observe(a,db)
    a.oneshot_plan.submit(scope_request())
    advice,read=a.oneshot_plan.analyze()
    grounded=[g for g in a.oneshot_plan.controller.goals.values() if g.parent_template_id]
    assert len(grounded)==matching_count
    assert all(g.conditional and 'item_ids' not in g.known_arguments for g in grounded)
    assert read is None and a.pending_candidate is None
    assert a.oneshot_plan.controller.extractor_calls==0
    assert advice.get('status') != 'native_single_action'


def test_single_collection_discovery_waits_for_real_evidence(tmp_path):
    a,db=make_agent(tmp_path);observe(a,db,orders=False)
    a.observed_user_ids.clear()
    a.oneshot_plan.submit(scope_request())
    _,r=a.oneshot_plan.analyze()
    assert r.tool_name=='get_user_details'
    assert not any(g.parent_template_id for g in a.oneshot_plan.controller.goals.values())
    a.observed_user_ids.add('u1')
    _,r=a.oneshot_plan.analyze()
    assert r.tool_name=='get_order_details'
    a.observed_order_ids.add(r.arguments['order_id'])
    _,r=a.oneshot_plan.analyze()
    assert r.tool_name=='get_order_details'
    a.observed_order_ids.add(r.arguments['order_id'])
    _,r=a.oneshot_plan.analyze()
    assert r is None


def test_single_concrete_action_normal_nonerror_receipt(tmp_path):
    a,db=make_agent(tmp_path);state=a.get_init_state();observe(a,db,orders=False)
    calls=0
    def ordinary(message,state):
        nonlocal calls
        state.messages.append(message);calls+=1
        if calls==1:
            return AssistantMessage.text(None,tool_calls=[ToolCall(id='single',name='analyze_actions',
                arguments={'actions':[{'tool':'cancel_pending_order','known_args':{'order_id':'#W1'}}]},requestor='assistant')])
        assert isinstance(message,ToolMessage) and not message.error
        assert json.loads(message.content)['status']=='native_single_action'
        return AssistantMessage.text('What is your cancellation reason?')
    result=generate_oneshot(a,ordinary,UserMessage(role='user',content='Cancel my order'),state)
    assert calls==2 and not result.tool_calls
    assert a.pending_candidate is None and a.oneshot_plan.controller is None
    events=[json.loads(l) for l in a.audit_path.read_text().splitlines()]
    assert any(e.get('decision')=='oneshot_single_action_passthrough' for e in events)
    assert not any(e.get('decision') in {'oneshot_interface_error','oneshot_shared_read','oneshot_analysis'} for e in events)


def test_schema_and_validator_agree_on_one_description(tmp_path):
    a,db=make_agent(tmp_path)
    observe(a,db,orders=False)
    schema=next(t for t in a.tools if t.name=='analyze_actions').openai_schema['function']['parameters']
    for payload in [scope_request(),{'actions':[{'tool':'cancel_pending_order','known_args':{'order_id':'#W1'}}]}]:
        jsonschema.validate(payload,schema)
        a.oneshot_plan.submit(payload)
    for payload in [{'actions':[]},{'actions':scope_request()['actions']*33}]:
        with pytest.raises(jsonschema.ValidationError):jsonschema.validate(payload,schema)
        with pytest.raises(ValueError):a.oneshot_plan.submit(payload)


@pytest.mark.parametrize('row',[
    {'tool':'not_a_tool','known_args':{}},
    {'tool':'cancel_pending_order','known_args':{'order_id':[]}},
    {'tool':'cancel_pending_order','known_args':{'invented':1}},
    {'tool':'cancel_pending_order','known_args':{'order_id':'#W1'},'scope':'all_pending_orders'},
])
def test_singleton_does_not_bypass_argument_checks(tmp_path,row):
    a,_=make_agent(tmp_path)
    with pytest.raises((ValueError,jsonschema.ValidationError)):
        a.oneshot_plan.submit({'actions':[row]})
    assert a.pending_candidate is None

def test_passthrough_count_in_per_task_and_arm_summary(tmp_path):
    import importlib.util
    from pathlib import Path
    p=Path(__file__).parents[1]/'experiments/graph_pilot/summarize.py'
    spec=importlib.util.spec_from_file_location('scope_summary_test',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    job=tmp_path/'runs/j';job.mkdir(parents=True)
    output=job/'attempt_1';output.mkdir()
    (tmp_path/'plan.json').write_text(json.dumps({'arms':['oneshot'],'jobs':[{'job_id':'j','task_id':'0','arm':'oneshot'}]}))
    (job/'job_meta.json').write_text(json.dumps({'returncode':0,'wall_seconds':1,'output_dir':str(output)}))
    (job/'results.json').write_text(json.dumps({'simulations':[{'reward_info':{'reward':1},'duration':1,'messages':[]}]}))
    events=[{'decision':'oneshot_single_action_passthrough'}, {'decision':'oneshot_single_action_passthrough'},
            {'decision':'oneshot_analysis','submission':1}]
    (output/'task_0.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    result=mod.summarize_suite(tmp_path)
    assert result['rows'][0]['oneshot_single_action_passthrough']==2
    assert result['arm_summary']['oneshot']['total_oneshot_single_action_passthrough']==2
    assert result['arm_summary']['oneshot']['avg_oneshot_single_action_passthrough']==2

@pytest.mark.parametrize('placeholder',['','  ','\t\n'])
def test_empty_order_placeholder_is_omitted_only_for_collection(tmp_path,placeholder):
    a,db=make_agent(tmp_path);observe(a,db,orders=False)
    payload=scope_request();payload['actions'][0]['known_args']={'order_id':placeholder}
    original=copy.deepcopy(payload)
    a.oneshot_plan.submit(payload)
    advice,read=a.oneshot_plan.analyze()
    assert payload==original
    assert 'order_id' not in a.oneshot_plan.controller.goals['a1'].known_arguments
    assert read.tool_name=='get_order_details'
    assert a.pending_candidate is None
    events=[json.loads(l) for l in a.audit_path.read_text().splitlines()]
    accepted=next(e for e in events if e.get('decision')=='oneshot_submission_accepted')
    assert accepted['actions']==original['actions']
    assert not any(e.get('decision')=='oneshot_interface_error' for e in events)


def test_replay_rejected_two_scope_payload(tmp_path):
    a,db=make_agent(tmp_path);observe(a,db,orders=False)
    payload={'actions':[
      {'known_args':{'order_id':''},'scope':'all_pending_orders','tool':'cancel_pending_order'},
      {'conditional':True,'known_args':{'order_id':''},'scope':'all_delivered_orders','tool':'return_delivered_order_items'}]}
    a.oneshot_plan.submit(payload)
    _,read=a.oneshot_plan.analyze()
    assert read is not None
    assert all('order_id' not in g.known_arguments for g in a.oneshot_plan.controller.goals.values())


@pytest.mark.parametrize('value',['#W1',None,[],0])
def test_real_or_invalid_scope_target_not_silently_dropped(tmp_path,value):
    a,_=make_agent(tmp_path)
    payload=scope_request();payload['actions'][0]['known_args']={'order_id':value}
    with pytest.raises((ValueError,jsonschema.ValidationError)):
        a.oneshot_plan.submit(payload)
