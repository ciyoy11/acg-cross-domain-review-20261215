"""Observe one existing run; stop on proven unresolved infrastructure failures.

Never retries or restarts jobs and never changes experiment code, inputs or
scores. A slow API call is not evidence that its process is dead.
"""
import argparse
import json
from pathlib import Path
import signal
import time


def classify(events,allowed_models):
    """Classify terminal model-call failures, not recovered intermediate errors."""
    last_call=None
    for row in events:
        if row.get('event')=='lambda_model_input':last_call=None
        if row.get('event')=='lambda_model_call':
            last_call=row
            if row.get('status')=='parsed' and row.get('model') not in allowed_models:
                return {'kind':'returned_model_mismatch','returned_model':row.get('model')}
        result=row.get('result') or {}
        if row.get('event')=='domain_lambda_construction' and result.get('reason')=='model_call_failed':
            error=result.get('error_type')
            if error=='ProviderError' or (last_call or {}).get('status')=='transport_error':
                return {'kind':'unrecovered_provider_error','error_type':error,
                    'http_status':(last_call or {}).get('http_status')}
            if error not in {'RuntimeError'}:
                return {'kind':'unexpected_model_callback_exception','error_type':error}
            if (last_call or {}).get('status') not in {'invalid_json','empty_content','truncated','refused'}:
                return {'kind':'unclassified_model_call_failure','error_type':error}
    return None


def read_json(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None


def audit_rows(path):
    # The writer may currently be midway through the final line.
    rows=[]
    for line in path.read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:continue
    return rows


def stop_owned_tree(pid,suite,entry_script='run_domain_pipeline.py'):
    import psutil
    try:parent=psutil.Process(pid)
    except psutil.NoSuchProcess:return []
    command=' '.join(parent.cmdline())
    if entry_script not in command or suite.name not in command:
        raise RuntimeError('PID does not identify the expected experiment pipeline')
    children=parent.children(recursive=True)
    stopped=[]
    # Prevent a completed child from triggering the next stage while stopping.
    parent.suspend()
    for proc in reversed(children):
        try:proc.terminate();stopped.append(proc.pid)
        except psutil.NoSuchProcess:pass
    parent.terminate();parent.resume();stopped.append(parent.pid)
    return stopped


def main():
    import psutil
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--controls',type=Path,required=True)
    p.add_argument('--pid',type=int,required=True)
    p.add_argument('--entry-script',choices=['run_domain_pipeline.py','resume_domain_controls.py'],default='run_domain_pipeline.py')
    a=p.parse_args();suite=a.suite.resolve()
    models=read_json(suite/'models.json')
    expected={models[k]['required_returned'] for k in ['agent_model','user_model','policy_model']}
    while True:
        failure=None
        for path in [*suite.glob('*/audits/*.jsonl'),*a.controls.glob('*/audit*.jsonl')]:
            failure=classify(audit_rows(path),expected)
            if failure:failure['audit']=str(path);break
        state={'updated':time.time(),'pipeline_pid':a.pid,'pipeline':read_json(suite/'pipeline_status.json'),
               'current_job':read_json(suite/'status.json'),'current_control':read_json(a.controls/'status.json')}
        if failure:
            state.update(status='stopped_unrecovered_infrastructure',failure=failure,
                         stopped_pids=stop_owned_tree(a.pid,suite,a.entry_script))
            (suite/'health.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
            return 2
        try:
            process=psutil.Process(a.pid)
            alive=process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
            command=' '.join(process.cmdline()) if alive else ''
            alive=alive and a.entry_script in command and suite.name in command
        except psutil.NoSuchProcess:alive=False
        if not alive:
            terminal=state['pipeline'] or {}
            state['status']='pipeline_completed' if terminal.get('stage')=='controls' and terminal.get('status')=='completed' else 'pipeline_stopped_requires_review'
            (suite/'health.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
            return 0 if state['status']=='pipeline_completed' else 1
        state['status']='running'
        (suite/'health.json').write_text(json.dumps(state,indent=2))
        time.sleep(5)


if __name__=='__main__':raise SystemExit(main())
