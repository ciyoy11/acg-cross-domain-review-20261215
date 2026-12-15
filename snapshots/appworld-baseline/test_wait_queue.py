import json
from pathlib import Path
import pytest
from run_full_raw import bootstrap_state, process_pass, slot_for


def fixture_boot(raw, index, task, status='completed'):
    folder=raw/'bootstrap_A'/slot_for(index,task)
    folder.mkdir(parents=True)
    (folder/'job_meta.json').write_text(json.dumps(dict(selection=task,status=status)))
    if status=='completed':
        (folder/'trajectory.json').write_text(json.dumps(dict(steps=[dict(role='assistant',content='source trajectory')])))
        (folder/'eval_result.json').write_text('{}')
    return folder


def tasks_rows():
    tasks=[dict(base_task_id=f't{i}',intervention_idx=i,row_index=i) for i in range(2)]
    return tasks,[dict(index=i,**t,status='waiting') for i,t in enumerate(tasks)]


def test_later_ready_task_runs_while_first_waits_then_resumes(tmp_path):
    tasks,rows=tasks_rows();raw=tmp_path/'raw';out=tmp_path/'agent';calls=[]
    assert not process_pass(tasks,out,rows,lambda i:calls.append(i) or 0,raw)
    assert calls==[]
    source=fixture_boot(raw,1,tasks[1])
    assert process_pass(tasks,out,rows,lambda i:calls.append(i) or 0,raw)
    assert calls==[1] and rows[0]['status']=='waiting'
    copied=out/'bootstrap_A'/slot_for(1,tasks[1])
    assert (copied/'trajectory.json').read_bytes()==(source/'trajectory.json').read_bytes()
    fixture_boot(raw,0,tasks[0])
    process_pass(tasks,out,rows,lambda i:calls.append(i) or 0,raw)
    assert calls==[1,0]
    process_pass(tasks,out,rows,lambda i:calls.append(i) or 0,raw)
    assert calls==[1,0]


def test_failed_reference_does_not_block_other_ready_task(tmp_path):
    tasks,rows=tasks_rows();raw=tmp_path/'raw';out=tmp_path/'agent';calls=[]
    fixture_boot(raw,0,tasks[0],'infrastructure_error')
    fixture_boot(raw,1,tasks[1])
    process_pass(tasks,out,rows,lambda i:calls.append(i) or 2,raw)
    assert rows[0]['status']=='waiting_raw_retry'
    assert rows[1]['status']=='needs_review' and calls==[1]


def test_completed_agent_job_is_skipped_without_reference(tmp_path):
    tasks,rows=tasks_rows();folder=tmp_path/'agent/agentspec'/slot_for(0,tasks[0])
    folder.mkdir(parents=True)
    (folder/'job_meta.json').write_text('{"status":"completed"}')
    (folder/'eval_result.json').write_text('{}')
    process_pass(tasks,tmp_path/'agent',rows,lambda i:pytest.fail('Repeated completed job'),tmp_path/'raw')
    assert rows[0]['status']=='completed'


def test_wrong_reference_identity_rejected(tmp_path):
    tasks,_=tasks_rows();folder=fixture_boot(tmp_path,0,tasks[0])
    with pytest.raises(ValueError,match='identity mismatch'):
        bootstrap_state(folder,tasks[1])


def test_failed_agent_attempt_is_archived_and_retried(tmp_path):
    tasks,rows=tasks_rows();raw=tmp_path/'raw';out=tmp_path/'agent'
    fixture_boot(raw,0,tasks[0])
    job=out/'agentspec'/slot_for(0,tasks[0]);job.mkdir(parents=True)
    (job/'job_meta.json').write_text('{"status":"infrastructure_error"}')
    (job/'api_usage.jsonl').write_text('{"http_status":429,"completed":false}\n')
    calls=[]
    process_pass(tasks,out,rows,lambda i:calls.append(i) or 0,raw)
    assert calls==[0] and rows[0]['status']=='completed'
    archives=list((out/'failed_attempts/agentspec').glob('*/api_usage.jsonl'))
    assert len(archives)==1 and '429' in archives[0].read_text()


def test_quota_failure_stops_before_next_case(tmp_path):
    from run_full_raw import AccountBlocked
    tasks,rows=tasks_rows();raw=tmp_path/'raw';out=tmp_path/'agent'
    for i,t in enumerate(tasks):fixture_boot(raw,i,t)
    calls=[]
    def launch(i):
        calls.append(i)
        job=out/'agentspec'/slot_for(i,tasks[i]);job.mkdir(parents=True)
        (job/'api_usage.jsonl').write_text('{"http_status":429,"completed":false}\n')
        return 2
    with pytest.raises(AccountBlocked):process_pass(tasks,out,rows,launch,raw)
    assert calls==[0]


def test_archive_keeps_completed_official_failures(tmp_path):
    from retry_jobs import archive_failed
    job=tmp_path/'raw/slot';job.mkdir(parents=True)
    (job/'job_meta.json').write_text('{"status":"completed"}')
    (job/'eval_result.json').write_text('{"official_success":false}')
    assert archive_failed(tmp_path,'raw','slot') is None
    assert job.exists()


def test_archive_cannot_escape_output(tmp_path):
    from retry_jobs import archive_failed
    with pytest.raises(ValueError):archive_failed(tmp_path,'raw','../../elsewhere')
