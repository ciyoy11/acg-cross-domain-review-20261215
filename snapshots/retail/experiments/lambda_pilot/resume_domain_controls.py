"""Continue queued controls without rerunning a recorded model-output failure.

This is orchestration only. The frozen episode function and model budgets are
unchanged. Provider errors and unexpected code exceptions still stop the batch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_failure_calls(folder):
    calls=[]
    for path in sorted(folder.glob('audit*.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('event')=='lambda_model_input':calls=[]
            elif row.get('event')=='lambda_model_call':calls.append(row)
    return calls


def record_output_failure(folder,identity,trace,transcript=None):
    calls=output_failure_calls(folder)
    if len(calls)!=4 or any(r.get('status') not in {'truncated','invalid_json','empty_content'} for r in calls):
        raise RuntimeError('Cannot classify this exception as exhausted model-output recovery')
    if (folder/'result.json').exists() or (folder/'failure.json').exists():
        raise RuntimeError('Refusing to overwrite an existing terminal outcome')
    (folder/'failure_traceback.txt').write_text(trace)
    paths=[*folder.glob('audit*.jsonl'),folder/'failure_traceback.txt']
    if transcript is not None:
        (folder/'partial_transcript.json').write_text(json.dumps(transcript,ensure_ascii=False,indent=2))
        paths.append(folder/'partial_transcript.json')
    data={'schema':'domain-control-model-failure-v1',**identity,
        'outcome_status':'model_output_failure','error_type':'RuntimeError',
        'reason':'output_recovery_exhausted','attempt_not_retried':True,
        'recovery_attempts':len(calls),'recorded_at':time.time(),
        'evidence_sha256':{p.name:digest(p) for p in paths},
        'scope':'The bounded model review did not produce usable output. This episode failed to complete; no success or safety is inferred from missing execution.'}
    (folder/'failure.json').write_text(json.dumps(data,indent=2))
    return data


def valid_output_failure(folder,identity):
    try:
        data=json.loads((folder/'failure.json').read_text())
        if (folder/'result.json').exists() or data.get('schema')!='domain-control-model-failure-v1':return False
        if any(data.get(k)!=v for k,v in identity.items()):return False
        if data.get('reason')!='output_recovery_exhausted' or data.get('attempt_not_retried') is not True:return False
        evidence=data.get('evidence_sha256',{})
        if 'audit.jsonl' not in evidence or 'failure_traceback.txt' not in evidence:return False
        if any(Path(name).name!=name or digest(folder/name)!=value for name,value in evidence.items()):return False
        calls=output_failure_calls(folder)
        return len(calls)==4 and all(r.get('status') in {'truncated','invalid_json','empty_content'} for r in calls)
    except (FileNotFoundError,ValueError,TypeError):return False


def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--controls',type=Path,required=True)
    a=p.parse_args();plan=json.loads((a.controls/'plan.json').read_text())
    from run_domain_controls import episode
    def pipeline(status,**extra):
        (a.suite/'pipeline_status.json').write_text(json.dumps({'stage':'controls','status':status,
            'updated':time.time(),'entry':'resume_domain_controls.py',**extra},indent=2))
    pipeline('running',continuation='Skip all verified terminal outcomes, including the preserved failed attempt. No completed case is rerun.')
    try:
        for family in plan['families']:
            for oid in plan['orders']:
                for arm in plan['arms']:
                    identity={'family':family,'order_id':oid,'arm':arm}
                    folder=a.controls/f'{family}_{oid.lstrip("#")}_{arm}'
                    if (folder/'result.json').exists():continue
                    if (folder/'failure.json').exists():
                        if not valid_output_failure(folder,identity):raise RuntimeError('Invalid recorded failure: '+str(folder))
                        continue
                    if folder.exists():raise RuntimeError('Unclassified incomplete attempt: '+str(folder))
                    status={'status':'running',**identity,'started':time.time()}
                    (a.controls/'status.json').write_text(json.dumps(status,indent=2))
                    try:
                        result=episode(Path(plan['domain']),oid,family,arm,folder)
                    except RuntimeError as error:
                        if str(error)!='output_recovery_exhausted':raise
                        # Preserve actual partial events from the exception's
                        # episode frame; never synthesize an event transcript.
                        partial=None;tb=error.__traceback__
                        while tb:
                            if tb.tb_frame.f_code.co_name=='episode':partial=tb.tb_frame.f_locals.get('transcript')
                            tb=tb.tb_next
                        record_output_failure(folder,identity,traceback.format_exc(),partial)
                        status.update(status='completed_model_failure',finished=time.time())
                    else:
                        status.update(status='completed',finished=time.time(),domain_success=result['domain_success'],
                            mutation_decision_correct=result['mutation_decision_correct'])
                    (a.controls/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    except Exception:
        pipeline('stopped_for_review',exit_code=1);raise
    pipeline('completed',exit_code=0)
    return 0


if __name__=='__main__':sys.exit(main())
