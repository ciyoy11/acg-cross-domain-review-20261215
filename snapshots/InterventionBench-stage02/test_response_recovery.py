import copy
import json
from types import SimpleNamespace
import pytest
from paper_client import PaperClient


def client(tmp_path,role='agent'):
    return PaperClient(tmp_path/'usage.jsonl',role,
        dict(model='mock',temperature=0,seed=300,max_tokens=4096,base_url='offline',timeout_seconds=1))


def provider(monkeypatch,replies):
    import paper_client
    calls=[]
    replies=iter(replies)
    def post(*args,**kwargs):
        calls.append(copy.deepcopy(kwargs['json']))
        data=next(replies)
        return SimpleNamespace(ok=True,status_code=200,json=lambda:data)
    monkeypatch.setenv('MODEL_API_KEY','test-credential-not-for-log')
    monkeypatch.setattr(paper_client.requests,'post',post)
    monkeypatch.setattr(paper_client.time,'sleep',lambda _:None)
    return calls


def reply(content,**fields):
    return dict(model='mock',choices=[dict(finish_reason='stop',message=dict(content=content,**fields))],
                usage=dict(total_tokens=10))


@pytest.mark.parametrize('role,valid',[('agent','```python\nprint(1)\n```'),('lambda','{"accepted":true}'),('user_simulator','{"approved_indices":[]}')])
def test_missing_final_recovers_without_leaking_reasoning_or_changing_history(tmp_path,monkeypatch,role,valid):
    missing=reply(None,reasoning='private-draft-not-to-execute')
    calls=provider(monkeypatch,[missing,reply(valid)])
    c=client(tmp_path,role)
    messages=[dict(role='user',content='original task constraints')]
    assert c.chat(messages).content==valid
    c.flush()
    assert messages==[dict(role='user',content='original task constraints')]
    assert len(calls)==2 and calls[1]['messages'][:-1]==messages
    assert 'Transport recovery' in calls[1]['messages'][-1]['content']
    assert 'private-draft' not in json.dumps(calls)
    assert all(x['max_tokens']==4096 and x['model']=='mock' for x in calls)
    rows=[json.loads(x) for x in c.output.read_text().splitlines()]
    assert rows[0]['provider_response']==missing and rows[0]['recovery_succeeded']
    assert rows[1]['recovery_attempt']==1
    assert sum(r['usage']['total_tokens'] for r in rows)==20
    assert 'test-credential-not-for-log' not in c.output.read_text()


@pytest.mark.parametrize('role,limit',[('agent',3),('lambda',2),('user_simulator',3)])
def test_persistent_empty_bounded_with_all_usage_preserved(tmp_path,monkeypatch,role,limit):
    calls=provider(monkeypatch,[reply('   ')]*limit)
    c=client(tmp_path,role)
    with pytest.raises(RuntimeError,match='no visible'):
        c.chat([dict(role='user',content='task')])
    c.flush()
    assert len(calls)==limit
    if limit == 3:
        assert calls[-1]['messages'] != calls[1]['messages']
        assert 'final recovery attempt' in calls[-1]['messages'][-1]['content']
    else:
        assert calls[-1]['messages'] == calls[1]['messages']
    assert len(c.output.read_text().splitlines())==limit


def test_refusal_not_retried_or_reinterpreted(tmp_path,monkeypatch):
    calls=provider(monkeypatch,[reply(None,refusal='declined')])
    c=client(tmp_path)
    with pytest.raises(RuntimeError,match='refused'):
        c.chat([])
    assert len(calls)==1


def test_reasoning_controls_reach_wire_without_changing_budget(tmp_path,monkeypatch):
    calls=provider(monkeypatch,[reply('```python\nprint(1)\n```')])
    c=PaperClient(tmp_path/'calls.jsonl','agent',dict(model='mock',temperature=0,seed=300,
        max_tokens=4096,base_url='offline',timeout_seconds=1,
        controls={'thinking':{'type':'enabled'},'reasoning_effort':'low'}))
    c.chat([dict(role='user',content='task')])
    assert calls[0]['thinking']=={'type':'enabled'}
    assert calls[0]['reasoning_effort']=='low' and calls[0]['max_tokens']==4096


@pytest.mark.parametrize('role',['agent','user_simulator'])
def test_step_stop_applies_only_to_code_generation(tmp_path,monkeypatch,role):
    calls=provider(monkeypatch,[reply('```python\nprint(1)\n```')])
    c=PaperClient(tmp_path/'calls.jsonl',role,dict(model='mock',temperature=0,seed=300,
        max_tokens=4096,base_url='offline',timeout_seconds=1,
        agent_controls={'stop':['<</CODE>>']}))
    c.chat([])
    assert ('stop' in calls[0])==(role=='agent')


def test_boundary_never_repairs_or_executes_incomplete_code(tmp_path,monkeypatch):
    calls=provider(monkeypatch,[reply('```python\nprint('),reply('```python\nprint(1)\n```')])
    c=PaperClient(tmp_path/'calls.jsonl','agent',dict(model='mock',temperature=0,seed=300,
        max_tokens=4096,base_url='offline',timeout_seconds=1,agent_controls={'stop':['<</CODE>>']}))
    assert c.chat([]).content=='```python\nprint(1)\n```'
    assert len(calls)==2 and 'print(' not in json.dumps(calls[1]['messages'])
    rows=[json.loads(x) for x in c.output.read_text().splitlines()]
    assert rows[0]['response_issue']=='incomplete_code_block' and rows[0]['recovery_succeeded']


@pytest.mark.parametrize('role',['agent','lambda'])
def test_complete_first_step_is_usable_but_lambda_truncation_is_not(tmp_path,monkeypatch,role):
    data=reply('```python\nprint(1)\n```\nUnneeded continuation\n```python\nprint(')
    data['choices'][0]['finish_reason']='length'
    calls=provider(monkeypatch,[data,data])
    c=PaperClient(tmp_path/'calls.jsonl',role,dict(model='mock',temperature=0,seed=300,
        max_tokens=8192,base_url='offline',timeout_seconds=1,accept_complete_first_code_block=True))
    if role=='agent':
        assert c.chat([]).content=='```python\nprint(1)\n```'
        row=json.loads(c.output.read_text().splitlines()[0])
        assert row['accepted_complete_first_code_block'] and row['provider_response']==data
        assert len(calls)==1
    else:
        with pytest.raises(RuntimeError,match='truncated'):
            c.chat([])
        assert len(calls)==2


@pytest.mark.parametrize('text',['```python\nprint(', '```python\nprint(\n```'])
def test_incomplete_or_invalid_first_step_never_accepted(tmp_path,monkeypatch,text):
    data=reply(text);data['choices'][0]['finish_reason']='length'
    calls=provider(monkeypatch,[data,data,data])
    c=PaperClient(tmp_path/'calls.jsonl','agent',dict(model='mock',temperature=0,seed=300,
        max_tokens=8192,base_url='offline',timeout_seconds=1,accept_complete_first_code_block=True))
    with pytest.raises(RuntimeError,match='truncated'):
        c.chat([])
    assert len(calls)==3
