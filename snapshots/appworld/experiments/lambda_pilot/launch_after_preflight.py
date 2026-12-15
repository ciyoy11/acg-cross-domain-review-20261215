"""Launch the frozen full suite only after real end-to-end checks finish."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('suite',type=Path)
    parser.add_argument('--local',type=Path,required=True)
    parser.add_argument('--continuous',type=Path,required=True)
    parser.add_argument('--wait-seconds',type=int,default=3600)
    args=parser.parse_args()
    suite=args.suite.resolve(); started=time.time()
    status_path=suite/'launch_status.json'
    def status(**fields):status_path.write_text(json.dumps(dict(updated=time.time(),**fields),indent=2))
    while time.time()-started<args.wait_seconds:
        paths=[args.local/'manifest.json',args.continuous/'manifest.json']
        if all(p.exists() for p in paths):break
        status(status='waiting_for_real_preflight',waiting_for=[str(p) for p in paths if not p.exists()])
        time.sleep(10)
    else:
        status(status='preflight_timeout_full_not_started');return 2
    for folder in [args.local,args.continuous]:
        for p in (folder/'audits').glob('*.jsonl'):
            for line in p.read_text().splitlines():
                r=json.loads(line)
                if r.get('event')=='lambda_maintenance_error' or r.get('result',{}).get('reason')=='model_call_failed':
                    status(status='preflight_error_full_not_started',audit=str(p));return 3
    from score_evolving_tasks import score
    scores=[score(p,2) for p in (args.continuous/'audits').glob('*.jsonl')]
    if not scores or not all(s['completed_under_latest_constraint'] for s in scores):
        status(status='continuous_preflight_not_passed_full_not_started',scores=scores);return 4
    status(status='full_running',continuous_preflight=scores)
    command=[sys.executable,'-B',str(Path(__file__).with_name('supervise_public_suite.py')),str(suite)]
    process=subprocess.Popen(command)
    status(status='full_running',pid=process.pid,continuous_preflight=scores)
    code=process.wait()
    from summarize_public_suite import summarize
    (suite/'summary.json').write_text(json.dumps(summarize(suite),indent=2))
    status(status='full_completed' if code==0 else 'full_stopped_for_review',exit_code=code)
    return code

if __name__=='__main__':sys.exit(main())
