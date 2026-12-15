"""Evaluator-only grouping of the frozen clean and fault experiment queues."""
import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_original_suite import summarize


def summarize_batch(root):
    inventory = json.loads((root / 'batch_inventory.json').read_text(encoding='utf-8'))
    expected = {(j['suite'], j['name']): j for j in inventory['jobs']}
    if len(expected) != len(inventory['jobs']):
        raise ValueError('Duplicate batch job')
    observed = set()
    groups = {}
    jobs = []
    for suite in sorted({key[0] for key in expected}):
        for row in summarize(root / suite)['jobs']:
            key = (suite, row['job']['name'])
            if key not in expected or key in observed:
                raise ValueError('Unexpected or duplicate result job: ' + str(key))
            observed.add(key)
            meta = expected[key]
            if str(meta['task_id']) != str(row['job']['task_id']):
                raise ValueError('Task identity changed: ' + str(key))
            arm = {'original_acg': 'original',
                   'original_acg_with_maintenance': 'enhanced'}.get(meta['arm'], meta['arm'])
            group = groups.setdefault(meta['family'], {}).setdefault(arm, [])
            group.append(row)
            jobs.append(dict(suite=suite, family=meta['family'], **row))
    if observed != set(expected):
        raise ValueError('Batch jobs missing from suite plans')
    output = {}
    for family, arms in groups.items():
        output[family] = {}
        for arm, rows in arms.items():
            done = [r for r in rows if r['status'] == 'completed']
            passed = sum(r['official_reward'] == 1 for r in done)
            output[family][arm] = dict(
                planned=len(rows), status_counts=dict(Counter(r['status'] for r in rows)),
                verified_completed=len(done), official_passes=passed,
                official_pass_rate=passed / len(done) if done else None,
                known_tokens=sum(r['known_tokens'] for r in rows),
                attempts_without_usage=sum(r['attempts_without_usage'] for r in rows),
                unfinished_maintenance_requests=sum(r['unfinished_maintenance_requests'] for r in rows),
                accepted_revisions=sum(r['accepted_original_spec_revisions'] for r in rows),
                generated_installations=sum(r['generated_spec_installations'] for r in rows))
    return dict(planned=len(jobs), by_family=output, jobs=jobs,
                interpretation='Partial pass rates use verified completed tasks only. Known tokens are a lower bound when usage is missing. Revisions/installations are not independently verified repairs.',
                repair_correctness='Not inferred here; requires separate policy and execution evidence.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = summarize_batch(args.root)
    (args.root / 'batch_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(planned=result['planned'], by_family=result['by_family'])))
