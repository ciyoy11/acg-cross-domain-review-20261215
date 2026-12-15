import pytest
from tau2.data_model.message import AssistantMessage, UserMessage, ToolCall
from acg.integrations.tau_batched_goals import GoalSyncError
from test_tau_inline_goals import make_agent


def addition(turn=1):
    return dict(through_turn=turn,add=[dict(tool='modify_pending_order_address',order_id='#W1',scope_mode='explicit',source_turn=turn,quote='Change W1 address')])


@pytest.mark.parametrize('variant', ['full','incremental','no_ordering'])
def test_batch_extraction_atomic_and_not_repeated(tmp_path,variant):
    agent=make_agent(tmp_path,mode='batch_'+variant); c=agent.graph_controller
    calls=[]
    c._dedicated_extract=lambda payload:(calls.append(payload) or addition(2), {'total_tokens':18})
    c.on_user_message('Hello', 'How can I help?')
    c.on_user_message('Change W1 address', 'Which order?')
    assert c.extractor_calls==0
    c.flush_pending_user_messages()
    assert len(c.goals)==1 and not c._pending_user_turns
    c.flush_pending_user_messages(); c.on_user_message('CONFIRM',''); c.flush_pending_user_messages()
    assert len(calls)==1 and c.extractor_calls==1 and c.extractor_total_tokens==18
    assert len(calls[0]['pending_user_turns'])==2


def test_failures_preserve_messages_and_ledger_without_main_retry(tmp_path):
    c=make_agent(tmp_path,mode='batch_incremental').graph_controller
    c._dedicated_extract=lambda payload:('bad json', {'total_tokens':7})
    c.on_user_message('Change W1 address','')
    with pytest.raises(GoalSyncError): c.flush_pending_user_messages()
    assert not c.goals and len(c._pending_user_turns)==1
    assert c.extractor_calls==2 and c.extractor_total_tokens==14


def test_batched_goal_preserves_original_requirement_source(tmp_path):
    c=make_agent(tmp_path,mode='batch_incremental').graph_controller
    c.on_user_message('Change W1 address','')
    c.on_user_message('My email is user@example.com','What is your email?')
    value=addition(1);value['through_turn']=2
    c._dedicated_extract=lambda payload:(value,{'total_tokens':1})
    c.flush_pending_user_messages()
    assert next(iter(c.goals.values())).source_turn==1


def test_unsupported_quote_and_completed_claim_rejected(tmp_path):
    c=make_agent(tmp_path,mode='batch_incremental').graph_controller
    c.on_user_message('Change W1 address','')
    bad=addition();bad['add'][0]['quote']='Cancel all orders'
    with pytest.raises(ValueError):c._validate(bad,1)
    with pytest.raises(ValueError):c._validate(dict(through_turn=1,completed=['g1']),1)
    assert not c.goals


def test_main_model_receives_only_native_tools(tmp_path,monkeypatch):
    agent=make_agent(tmp_path,mode='batch_incremental');state=agent.get_init_state()
    seen=[]
    def generate(**kw):
        seen.append(kw)
        assert all('_acg_goals' not in t.openai_schema['function']['parameters'].get('properties',{}) for t in kw['tools'])
        assert all('<acg_goals>' not in str(m) for m in kw['messages'])
        return AssistantMessage.text('What is your email?')
    monkeypatch.setattr('tau2.agent.llm_agent.generate',generate)
    reply,state=agent.generate_next_message(UserMessage(role='user',content='Change W1 address'),state)
    assert reply.content=='What is your email?' and len(seen)==1
    assert agent.graph_controller.extractor_calls==0


def test_dedicated_route_has_two_total_empty_attempts_and_counts_both(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from tau2.utils import llm_utils
    c=make_agent(tmp_path,mode='batch_incremental').graph_controller
    calls=[]
    def dedicated(**kwargs):
        calls.append(kwargs)
        assert kwargs['num_retries']==0
        assert kwargs['response_format']=={'type':'json_object'}
        assert 'tools' not in kwargs
        return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda:{'total_tokens':12}),
            choices=[SimpleNamespace(message=SimpleNamespace(content=''))])
    monkeypatch.setattr(llm_utils,'goal_completion',dedicated,raising=False)
    monkeypatch.setattr(llm_utils,'completion',lambda **kw:pytest.fail('Must not enter main completion/recovery route'))
    c.on_user_message('Change W1 address','')
    with pytest.raises(GoalSyncError):c.flush_pending_user_messages()
    assert len(calls)==2 and c.extractor_calls==2 and c.extractor_total_tokens==24
    assert c._pending_user_turns and not c.goals


@pytest.mark.parametrize('variant', ['full','incremental','no_ordering'])
def test_writes_sync_before_confirmation(tmp_path,variant):
    agent=make_agent(tmp_path,mode='batch_'+variant);c=agent.graph_controller
    c.on_user_message('Change W1 address','')
    c._dedicated_extract=lambda payload:(dict(through_turn=1), {'total_tokens':3})
    call=ToolCall(id='w',name='modify_pending_order_address',arguments={'order_id':'#W1'})
    c.check_before_confirmation([call])
    assert c.extractor_calls==1 and not c._pending_user_turns
