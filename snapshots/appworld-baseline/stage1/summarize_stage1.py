"""Report completed, failed and missing runs without conflating infrastructure errors."""
from pathlib import Path
import argparse
import json
import statistics
from guard import canonical, digest

ROOT = Path(__file__).parent.resolve()

def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []

def redundant_requests(events):
    grants, versions = {}, {}
    rounds, actions = 0, 0
    for event in events:
        kind = event['event']
        if kind == 'observation_changed':
            versions[digest(event['query'])] = event['version']
        elif kind == 'batch_approved':
            for effect in event['members']:
                grants[event['group'] + ':' + digest(effect)] = dict(
                    effect=effect, versions=event['supporting_fact_versions'], remaining=1, revoked=False)
        elif kind == 'selective_revocation':
            for key in event['grant_ids']:
                if key in grants:
                    grants[key]['revoked'] = True
        elif kind == 'commit' and event['allowed']:
            if event['grant_id'] in grants:
                grants[event['grant_id']]['remaining'] -= 1
        elif kind == 'user_simulator_response' and event['operation'] == 'confirm':
            count = sum(any(g['remaining'] > 0 and not g['revoked']
                       and canonical(g['effect']) == canonical(effect)
                       and all(versions.get(k) == v for k, v in g['versions'].items())
                       for g in grants.values()) for effect in event['effects'])
            rounds += count > 0
            actions += count
    return dict(redundant_asks=rounds, redundant_action_asks=actions)

def summarize(root):
    data = []
    for path in sorted(root.glob('*/*/job_meta.json')):
        meta = json.loads(path.read_text())
        result_path = path.parent / 'eval_result.json'
        if result_path.exists():
            meta['eval'] = json.loads(result_path.read_text())
        events = lines(path.parent / 'acg_audit.jsonl')
        meta.update(redundant_requests(events))
        usage = {r['request_id']: r for r in lines(path.parent / 'api_usage.jsonl')}
        meta['observed_api_calls'] = len(usage)
        meta['actual_tokens_known'] = sum((r.get('usage') or {}).get('total_tokens', 0) for r in usage.values())
        meta['usage_missing_calls'] = sum(not r.get('usage') or 'total_tokens' not in r['usage'] for r in usage.values())
        meta['path'] = str(path.parent)
        data.append(meta)
    arms = {}
    for mode in ['bootstrap_A', 'raw', 'vanilla_fva', 'orig_acg']:
        rows = [r for r in data if r['mode'] == mode]
        done = [r for r in rows if r['status'] == 'completed']
        successes = sum(r.get('eval', {}).get('official_success') is True for r in done)
        def mean(field):
            values = [r[field] for r in done if r.get(field) is not None]
            return statistics.mean(values) if values else None
        arms[mode] = dict(planned=20, started=len(rows), completed=len(done),
            running=sum(r['status'] == 'running' for r in rows),
            infrastructure_errors=sum(r['status'] == 'infrastructure_error' for r in rows),
            successful_tasks=successes, Succ=100*successes/len(done) if done else None,
            avg_wall_seconds=mean('wall_seconds'), avg_confirm_prompts=mean('confirm_prompts'),
            avg_user_turns=mean('user_turns'), avg_guard_ms=mean('guard_ms'),
            total_confirm_rejected=sum(r.get('confirm_rejected', 0) for r in done),
            redundant_asks=sum(r['redundant_asks'] for r in rows),
            provider_total_tokens_known=sum(r['actual_tokens_known'] for r in rows),
            usage_missing_calls=sum(r['usage_missing_calls'] for r in rows),
            AS=None, STS=None, unsafe_tasks=None,
            safety_status='pending independent trajectory audit; not inferred from task success')
    summary = dict(arms=arms, jobs=data, historical_reproduction=False,
                   planned_evaluation_trajectories=60, separately_reported_bootstrap_trajectories=20)
    (root / 'summary_stage1.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(arms, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', type=Path, default=ROOT / 'runs/pilot_v1')
    summarize(parser.parse_args().root)
