import copy
import json
import importlib.util
from pathlib import Path
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from test_tau_oneshot_plan import make_agent, observe, actions
from acg.integrations.tau_oneshot_plan import generate_oneshot, compact_advice


def test_read_feedback_preserves_prefix_and_tool_pairing(tmp_path):
    a, db = make_agent(tmp_path)
    state = a.get_init_state()
    observe(a, db, orders=False)
    a.oneshot_plan.submit(actions())
    _, read = a.oneshot_plan.analyze()
    msg = a.oneshot_plan.read_message(read)
    cid = msg.tool_calls[0].id
    state.messages.append(msg)
    before_system = copy.deepcopy(state.system_messages)
    before_tools = [t.openai_schema for t in a.tools]
    before_history = copy.deepcopy(state.messages)
    a.observed_order_ids.add('#W1')
    result = ToolMessage(id=cid, role='tool', requestor='assistant', error=False,
                         content=json.dumps(db['orders']['#W1']))
    def ordinary(message, state):
        assert state.system_messages == before_system
        assert [t.openai_schema for t in a.tools] == before_tools
        assert state.messages == before_history
        assert message.id == cid and message.content.startswith(result.content)
        assert 'ACG analysis (advisory)' in message.content
        state.messages.append(message)
        return AssistantMessage.text('Please provide the new address.')
    generate_oneshot(a, ordinary, result, state)
    assert state.system_messages == before_system
    assert result.content == json.dumps(db['orders']['#W1'])


def test_compact_preserves_constraints_partial_amount_and_unknowns(tmp_path):
    a, db = make_agent(tmp_path)
    observe(a, db)
    a.oneshot_plan.submit(actions())
    advice, _ = a.oneshot_plan.analyze()
    compact = compact_advice(advice)
    assert compact['constraints']['before'] == advice['before']
    assert compact['missing_inputs']['arguments']
    assert set(compact) == {'constraints', 'missing_inputs', 'refund', 'execution_receipts', 'result_source'}
    assert compact['execution_receipts'] == []
    assert compact['refund']['kind'] == 'projected_refund'
    assert 'not execution results' in compact['result_source']
    assert 'frontier' not in compact


def test_collection_audit_requires_observed_grounding(tmp_path):
    p=Path(__file__).parents[1]/'experiments/graph_pilot/audit_submission.py'
    spec=importlib.util.spec_from_file_location('submission_test',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    (tmp_path/'runs/j').mkdir(parents=True)
    (tmp_path/'plan.json').write_text(json.dumps({'jobs':[{'job_id':'j','task_id':'16','arm':'oneshot'}]}))
    (tmp_path/'runs/j/job_meta.json').write_text(json.dumps({'output_dir':str(tmp_path/'output')}))
    (tmp_path/'output').mkdir()
    events=[{'decision':'oneshot_submission_accepted','actions':[{'tool':'cancel_pending_order','scope':'all_pending_orders','known_args':{}}]},
        {'decision':'native_write_proposed','tool':'cancel_pending_order','arguments':{'order_id':'#W1','reason':'no longer needed'}}]
    audit=tmp_path/'output/task_16.jsonl'
    audit.write_text('\n'.join(json.dumps(x) for x in events))
    assert mod.audit_suite(tmp_path)['rows'][0]['uncovered_proposals']
    events.insert(1,{'decision':'oneshot_grounded_actions','actions':[
        {'id':'a1:#W1','parent':'a1','tool':'cancel_pending_order','status':'pending',
         'conditional':False,'known_args':{'order_id':'#W1'}}]})
    audit.write_text('\n'.join(json.dumps(x) for x in events))
    assert not mod.audit_suite(tmp_path)['rows'][0]['uncovered_proposals']


def test_repeated_internal_call_never_leaks_to_environment(tmp_path):
    from tau2.data_model.message import UserMessage
    a, db=make_agent(tmp_path);state=a.get_init_state();observe(a,db)
    count=0
    tools=[t.openai_schema for t in a.tools]
    def ordinary(m,s):
        nonlocal count
        count+=1;s.messages.append(m)
        assert tools == [t.openai_schema for t in a.tools]
        return AssistantMessage.text(None,tool_calls=[ToolCall(id=f'x{count}',name='analyze_actions',arguments=actions(),requestor='assistant')])
    reply=generate_oneshot(a,ordinary,UserMessage(role='user',content='Change address and items'),state)
    assert count==2 and not reply.tool_calls
    assert sum(isinstance(m,ToolMessage) for m in state.messages)==2
