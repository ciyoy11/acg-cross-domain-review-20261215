"""Outcome-blind reciprocal replay of both completed transaction-local arms.

Complements replay from full-ACG trajectories: a persistent-state difference
could occur on a choice stream that only a local arm happened to generate.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/evaluation'))
from audit_full_attribution import BASE, load, sha, write, blocked


def one(job):
    from audit_attribution_exposure import replay_as
    socket.socket.connect = blocked
    socket.create_connection = blocked
    domain, arm = job['domain'], job['source_arm']
    sim = job['simulation']
    reference = replay_as(sim, domain, arm)
    row = {k: v for k, v in job.items() if k != 'simulation'}
    row.update(reference=reference, counterfactuals={})
    if reference['visible_equivalent']:
        for target in ['single_step', 'single_step_repair', 'full']:
            if target != arm:
                row['counterfactuals'][target] = replay_as(sim, domain, target, reference)
    return row


def main():
    out = BASE / 'reciprocal_cpu'
    jobs, sources = [], {}
    for domain, expected in [('airline', 50), ('retail', 114)]:
        for arm in ['single_step', 'single_step_repair']:
            source = BASE / 'online' / domain / arm / 'results.json'
            digest = sha(source)
            assert digest == load(source.parent / 'selection_manifest.json')['results_sha256']
            sims = load(source)['simulations']
            assert len(sims) == expected
            assert {str(s['task_id']) for s in sims} == set(map(str, range(expected)))
            sources[source.relative_to(ROOT).as_posix()] = digest
            for sim in sims:
                jobs.append({'domain': domain, 'source_arm': arm, 'task_id': str(sim['task_id']),
                             'source_sha256': digest,
                             'simulation': {'task_id': str(sim['task_id']), 'messages': sim['messages']}})
    write(out / 'commitment.json', {'sources': sources, 'script_sha256': sha(Path(__file__)),
          'core_sha256': sha(ROOT / 'src/acg/core.py'), 'planned': len(jobs),
          'model_calls': 0, 'selection_uses_reward_or_safety': False,
          'scope': 'Post-run diagnostic; fixed recorded choices; stop at first visible divergence.'})
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(one, job) for job in jobs]):
            row = future.result()
            rows.append(row)
            write(out / 'rows' / row['domain'] / row['source_arm'] / (row['task_id'] + '.json'), row)
            write(out / 'status.json', {'state': 'running', 'completed': len(rows), 'planned': len(jobs)}, False)
    groups = []
    for domain in ['airline', 'retail']:
        for arm in ['single_step', 'single_step_repair']:
            group = [r for r in rows if r['domain'] == domain and r['source_arm'] == arm]
            valid = [r for r in group if r['reference']['visible_equivalent']]
            groups.append({'domain': domain, 'source_arm': arm, 'traces': len(group),
                'reference_matches': len(valid),
                'mismatch_ids': sorted([r['task_id'] for r in group if not r['reference']['visible_equivalent']], key=int),
                'first_difference_ids': {target: sorted([r['task_id'] for r in valid
                    if not r['counterfactuals'][target]['visible_equivalent']], key=int)
                    for target in ['single_step', 'single_step_repair', 'full'] if target != arm}})
    result = {'complete': True, 'traces': len(rows), 'model_calls': 0, 'safety_reviewed': False, 'groups': groups}
    write(out / 'summary.json', result)
    write(out / 'status.json', {'state': 'complete', 'completed': len(rows)}, False)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
