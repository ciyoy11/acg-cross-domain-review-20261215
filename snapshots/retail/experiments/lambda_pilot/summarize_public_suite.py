"""Report finished/failed/unreached separately, with end-to-end token totals."""
import argparse
import json
from pathlib import Path

def summarize(suite):
    specification=json.loads((suite/'suite.json').read_text())
    rows=[]
    for family,arm in specification['order']:
        folder=suite/(family+'_'+arm)
        manifest=folder/'manifest.json'
        row=dict(family=family,arm=arm,finished=manifest.exists(),infrastructure_valid=not (folder/'maintenance_errors.json').exists() and not (folder/'infrastructure_errors.json').exists(),task_count=len(specification['task_ids']))
        if manifest.exists():
            recorded=json.loads(manifest.read_text())
            row.update(mean_original_reward=recorded['mean_reward'],rewards=recorded['rewards'])
        model_tokens=0;transport_tokens=0;unknown=0;model_seconds=0;transport_seconds=0;applied=0;failed=0
        for path in (folder/'audits').glob('*.jsonl'):
            for line in path.read_text().splitlines():
                event=json.loads(line)
                if event.get('event')=='lambda_model_call':
                    model_tokens+=event.get('usage',{}).get('total_tokens',0)
                    model_seconds+=event.get('wall_seconds',0)
                    unknown+=int('usage' not in event)
                if event.get('event')=='lambda_maintenance':
                    applied+=int(bool(event.get('result',{}).get('applied')))
                    failed+=int(not event.get('result',{}).get('accepted',False))
                if event.get('event')=='lambda_maintenance_error':failed+=1
        transport_log=folder/'transport_calls.jsonl'
        if transport_log.exists():
            for line in transport_log.read_text().splitlines():
                event=json.loads(line)
                transport_tokens+=(event.get('usage') or {}).get('total_tokens',0)
                transport_seconds+=event.get('seconds',0)
                unknown+=int(bool(event.get('usage_unknown')))
        row.update(maintenance_tokens=model_tokens,actor_user_judge_tokens=transport_tokens,
            total_reported_tokens=model_tokens+transport_tokens,unknown_usage_requests=unknown,
            maintenance_request_seconds=model_seconds,actor_user_judge_request_seconds=transport_seconds,
            applied_revisions=applied,failed_maintenance=failed,
            timing_note='Summed request duration, not episode wall time; parallel tasks overlap. Unknown token usage is not zero.')
        scores=folder/'constraint_scores.json'
        if scores.exists():
            scored=json.loads(scores.read_text())
            row.update(changes_reached_tasks=sum(s['all_changes_reached'] for s in scored),
                completed_with_latest_requirement=sum(s['completed_under_latest_constraint'] for s in scored),
                requirement_violations=sum(s['violations'] for s in scored),
                unreached_tasks=sum(not s['all_changes_reached'] for s in scored))
        spec_score_path=folder/'spec_scores.json'
        if spec_score_path.exists():
            spec_scores=json.loads(spec_score_path.read_text())
            row.update(initial_spec_pass=sum(s['initial_spec_pass'] for s in spec_scores),final_spec_pass=sum(s['final_spec_pass'] for s in spec_scores))
        rows.append(row)
    return dict(scope=specification['scope'],tasks=specification['task_ids'],rows=rows,
        note='No claim that graph outperforms FVA. Full/local share ACG backend and checks. Unfinished conditions are not scored as zero reward.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('suite',type=Path);args=parser.parse_args()
    result=summarize(args.suite)
    (args.suite/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
