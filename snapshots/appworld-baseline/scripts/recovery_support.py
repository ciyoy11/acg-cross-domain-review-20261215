"""Shared first-valid recovery and zero-label health checks."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/evaluation')]
import runtime_common as common
from runtime_common import utc_now, write_json
from merge_tau_recoveries import is_valid
from finalize_tau_crossmodel_condition import validate_models

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect_attempts(folder,ids,config):
    selected,provenance,tasks={},[],{}
    template=None
    for manifest_path in sorted(folder.glob('attempt*/attempt_manifest.json'),key=lambda p:int(p.parent.name[7:])):
        record=load(manifest_path)
        payload_path=manifest_path.parent/'raw_results.json'
        if not payload_path.exists():
            continue
        if sha(payload_path)!=record['raw_sha256']:
            raise ValueError('archived attempt changed')
        data=load(payload_path)
        template=template or data
        for task in data['tasks']:
            t=str(task['id'])
            if t in tasks and tasks[t]!=task:
                raise ValueError('task definitions changed across attempts')
            tasks[t]=task
        seen=set()
        for sim in data['simulations']:
            t=str(sim['task_id'])
            if t in seen or t not in record['requested_task_ids'] or t not in ids:
                raise ValueError('invalid attempt task inventory')
            seen.add(t)
            if is_valid(sim) and t not in selected:
                validation=validate_models([sim],config['agent_model']['wire_model'],config['user_model']['wire_model'])
                if not validation['valid']:
                    raise ValueError('wrong returned model; do not merge')
                selected[t]=sim
                provenance.append({'task_id':t,'attempt':record['attempt'],'raw_sha256':record['raw_sha256']})
    return selected,provenance,tasks,template


def archive_attempt(adir,source,attempt,requested,exit_code,recovered=False):
    record={'attempt':attempt,'requested_task_ids':requested,'exit_code':exit_code,
            'finished_at':utc_now(),'recovered_after_supervisor_exit':recovered}
    if source.exists():
        payload=load(source)
        if not isinstance(payload.get('simulations'),list):
            from tau2.data_model.simulation import Results
            payload=Results.load(source).model_dump(mode='json')
        write_json(adir/'raw_results.json',payload)
        record.update(raw_sha256=sha(adir/'raw_results.json'),original_results_path=str(source),original_sha256=sha(source))
    write_json(adir/'attempt_manifest.json',record)


def probe(*,endpoint,model,key_env,extra_body,mode):
    command=[str(common.PYTHON),str(ROOT/'scripts/smoke_openai_compat_model.py'),
             '--endpoint',endpoint,'--model',model,'--key-env',key_env,
             '--extra-body',json.dumps(extra_body,separators=(',',':')),'--mode',mode,'--timeout','240']
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=250,check=False)
    lines=[s for s in result.stdout.splitlines() if s.strip()]
    if not lines:
        detail=result.stderr[-1000:]
        key=os.environ.get(key_env)
        if key:detail=detail.replace(key,'[REDACTED]')
        detail=re.sub(r'sk-[A-Za-z0-9_-]+','[REDACTED]',detail)
        raise RuntimeError(f'empty health-probe output for {model}/{mode}: {detail}')
    payload=json.loads(lines[-1])
    if payload.get('model')!=model:
        raise RuntimeError(f'health-probe exact-model failure for {model}/{mode}')
    valid=common.semantic_text_ack(model,payload) if mode=='text' else bool(payload.get('valid'))
    if not valid:raise RuntimeError(f'health-probe protocol failure for {model}/{mode}')
    payload.update(process_exit_code=result.returncode,accepted_by_frozen_health_rule=True,probe_timeout_seconds=240)
    return payload
