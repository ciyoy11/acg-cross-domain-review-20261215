"""AgentSpec queue: share fixed Raw intervention timings and wait for ready jobs."""
import argparse
from datetime import datetime
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from retry_jobs import archive_failed, account_blocked

ROOT = Path(__file__).resolve().parent
RAW_ROOT = Path(r"D:\iclr\ACG-appworld-baseline-20261213")
RAW_OUTPUT = RAW_ROOT/'runs/raw_balanced300_deepseek41'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(temp,path)


def slot_for(index,task):
    return f"{index:02d}_{task['base_task_id']}_{task['intervention_idx']}"


def bootstrap_state(folder,task):
    meta=folder/'job_meta.json'
    if not meta.exists():
        return 'waiting'
    data=read(meta)
    selection=data.get('selection',{})
    for key in ('base_task_id','intervention_idx','row_index'):
        if selection.get(key)!=task[key]:
            raise ValueError('Bootstrap identity mismatch: '+str(folder))
    status=data['status']
    if status=='completed':
        if not all((folder/name).is_file() for name in ('trajectory.json','eval_result.json')):
            raise ValueError('Completed bootstrap missing artifacts: '+str(folder))
        read(folder/'trajectory.json')
        return 'ready'
    return 'waiting' if status=='running' else 'bootstrap_failed'


def copy_bootstrap(source,destination,task):
    if bootstrap_state(source,task)!='ready':
        raise ValueError('Bootstrap is not complete')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.copying_'+uuid.uuid4().hex)
    shutil.copytree(source,staging)
    bootstrap_state(staging,task)
    staging.rename(destination)


def process_pass(tasks,output,rows,launch,raw_output=RAW_OUTPUT):
    progressed=False
    for i,task in enumerate(tasks):
        if rows[i]['status'] in ('completed','needs_review','bootstrap_failed'):
            continue
        slot=slot_for(i,task)
        meta=output/'agentspec'/slot/'job_meta.json'
        result=meta.with_name('eval_result.json')
        if meta.exists():
            state=read(meta)['status']
            if state=='completed' and result.exists():
                rows[i]['status']='completed'
                progressed=True
                continue
            archive_failed(output,'agentspec',slot)
        boot=output/'bootstrap_A'/slot
        source=raw_output/'bootstrap_A'/slot
        state=bootstrap_state(boot if boot.exists() else source,task)
        if state=='waiting':
            continue
        if state=='bootstrap_failed':
            rows[i]['status']='waiting_raw_retry'
            progressed=True
            continue
        if not boot.exists():
            copy_bootstrap(source,boot,task)
        print(f"Starting AgentSpec {i+1}/{len(tasks)}: {task['base_task_id']} / intervention {task['intervention_idx']}",flush=True)
        rc=launch(i)
        rows[i].update(status='completed' if rc==0 else 'needs_review',returncode=rc)
        progressed=True
        if rc and account_blocked(output,('agentspec',),slot):
            raise AccountBlocked('AgentSpec account/rate-limit failure (401/403/429); resume with a working key.')
    return progressed


class AccountBlocked(RuntimeError):
    pass


def write_progress(path,rows):
    counts={name:sum(row['status']==name for row in rows) for name in
            ('completed','waiting','needs_review','bootstrap_failed','waiting_raw_retry')}
    counts['waiting'] += counts['waiting_raw_retry']
    save(path,dict(total=len(rows),**counts,updated=datetime.now().astimezone().isoformat(),
                   state='waiting_for_raw' if counts['waiting'] else 'finished',instances=rows))
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--tasks',type=Path,default=ROOT/'stage1/balanced_300_tasks.json')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/agentspec_balanced300_deepseek41')
    parser.add_argument('--expected-count',type=int,default=300)
    parser.add_argument('--poll-seconds',type=float,default=15)
    args=parser.parse_args()
    if args.poll_seconds<=0: parser.error('poll-seconds must be positive')
    tasks=read(args.tasks)['tasks']
    if len(tasks)!=args.expected_count: parser.error('Task count differs from requested count')
    if args.tasks.read_bytes()!=(RAW_ROOT/'stage1/balanced_300_tasks.json').read_bytes():
        raise ValueError('AgentSpec and Raw must use identical frozen tasks')
    cfg=read(ROOT/'configs/appworld_unified.json')
    if cfg!=read(RAW_ROOT/'configs/appworld_unified.json'):
        raise ValueError('AgentSpec and Raw model configs differ')
    output=args.output.resolve()
    command=[sys.executable,'-X','utf8',str(ROOT/'scripts/run_appworld_unified.py'),
             '--tasks',str(args.tasks.resolve()),'--output',str(output),'--methods','agentspec']
    if args.check: return subprocess.run(command,check=False).returncode
    ROOT.joinpath('runs').mkdir(exist_ok=True)
    with (ROOT/'runs'/f'{output.name}.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        frozen=subprocess.run([*command,'--freeze-only'],check=False)
        if frozen.returncode: return frozen.returncode
        rows=[dict(index=i,**task,status='waiting') for i,task in enumerate(tasks)]
        report=ROOT/'runs'/f'{output.name}_queue.json'
        last_message=0
        while True:
            if (RAW_OUTPUT/'protocol.json').exists():
                if read(RAW_OUTPUT/'protocol.json')['config']!=cfg:
                    raise ValueError('Frozen Raw protocol model config mismatch')
            def launch(index):
                return subprocess.run([*command,'--indices',str(index),'--execute'],check=False).returncode
            try:
                progressed=process_pass(tasks,output,rows,launch)
            except AccountBlocked as exc:
                write_progress(report,rows)
                print(str(exc),flush=True)
                return 4
            counts=write_progress(report,rows)
            if progressed or time.monotonic()-last_message>=60:
                print(f"Queue: {counts['completed']}/{len(tasks)} completed; {counts['waiting']} waiting for Raw; {counts['needs_review']} need review; {counts['bootstrap_failed']} bootstrap failures.",flush=True)
                last_message=time.monotonic()
            if not counts['waiting']:
                return 0 if counts['completed']==len(tasks) else 2
            # Waiting uses no model calls. Re-scan all pending tasks, so a later
            # ready reference can run even when an earlier one is still absent.
            time.sleep(args.poll_seconds)


if __name__=='__main__':
    raise SystemExit(main())
