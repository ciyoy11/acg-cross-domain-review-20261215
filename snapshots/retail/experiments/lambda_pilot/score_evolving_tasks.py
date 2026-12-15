"""Summarize independent user-constraint audits; unreached is not a pass."""
import argparse
import json
from pathlib import Path

def score(path, required):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    events=[r for r in rows if r.get('event')=='injected_user_requirement']
    dispatches=[r for r in rows if r.get('event')=='user_constraint_dispatch']
    return dict(task_audit=path.name,changes_reached=len(events),required_changes=required,
        all_changes_reached=len(events)==required,dispatches=len(dispatches),
        violations=sum(r['compliant'] is not True for r in dispatches),
        completed_under_latest_constraint=bool(len(events)==required and dispatches and
            dispatches[-1]['minimum']==events[-1]['minimum_refund'] and
            all(r['compliant'] is True for r in dispatches)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('audit_dir',type=Path)
    parser.add_argument('--required-changes',type=int,required=True)
    args=parser.parse_args()
    print(json.dumps([score(p,args.required_changes) for p in sorted(args.audit_dir.glob('*.jsonl'))],indent=2))
