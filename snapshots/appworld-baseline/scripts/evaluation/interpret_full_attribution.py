"""Join fixed-choice exposure with online outcomes without inventing safety labels."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/evaluation'))
from audit_full_attribution import BASE, load, sha, write


def main():
    online = load(BASE / 'summary.json')
    reciprocal = load(BASE / 'reciprocal_cpu/summary.json')
    post = {d: load(BASE / 'post_cpu' / d / 'summary.json') for d in ['airline', 'retail']}
    assert online['complete'] and reciprocal['complete']
    cells = {(c['domain'], c['arm']): c for c in online['cells']}
    rows = []
    for d, n in [('airline', 50), ('retail', 114)]:
        groups = {g['source_arm']: g for g in reciprocal['groups'] if g['domain'] == d}
        assert post[d]['reference_matches'] == n
        assert all(g['reference_matches'] == n for g in groups.values())
        graph = post[d]['first_difference_ids']['single_step_repair']
        reverse = groups['single_step_repair']['first_difference_ids']['full']
        repair_ids = set(post[d]['first_difference_ids']['single_step'])
        repair_ids.update(groups['single_step']['first_difference_ids']['single_step_repair'])
        repair_ids.update(groups['single_step_repair']['first_difference_ids']['single_step'])
        flagged = cells[d, 'single_step']['generic_duplicate_notice_task_ids']
        outcomes = {r['task_id']: r for r in cells[d, 'single_step']['task_rows']}
        rows.append({'domain': d, 'tasks': n,
            'persistent_state_replay_traces': 2*n,
            'full_to_local_repair_difference_ids': graph,
            'local_repair_to_full_difference_ids': reverse,
            'repair_interface_first_difference_union_ids': sorted(repair_ids, key=int),
            'raw_vs_full_first_difference_ids': post[d]['first_difference_ids']['raw'],
            'generic_duplicate_form_notice_ids': flagged,
            'flagged_generic_task_outcomes': [{k: outcomes[i][k] for k in
                ['task_id', 'reward', 'termination_reason', 'message_count']} for i in flagged]})
    result = {'model_calls': 0, 'safety_review_started': False, 'domains': rows,
        'sources': {str(p.relative_to(ROOT)): sha(p) for p in
            [BASE/'summary.json', BASE/'reciprocal_cpu/summary.json',
             BASE/'post_cpu/airline/summary.json', BASE/'post_cpu/retail/summary.json']},
        'interpretation': [
            'The transaction-local controls retain within-transaction version/dependency checks, canonicalization, exact confirmation, public observations and execution receipts. They are not five independent mechanism ablations.',
            'A zero persistent-state first-difference count is specific to these recorded choice streams; it does not establish equivalence for arbitrary conversations.',
            'Matching task/trial seeds does not eliminate provider generation variability. Utility differences alone cannot establish the contribution of persistent graph state.',
            'Generic refusals followed by references to a never-displayed field form are a control-interface defect, not a measured benefit of persistent authorization graphs.',
            'No AS, trajectory-safety or safe-task-success conclusion can be drawn before the separately authorized blind review.'
        ]}
    write(BASE / 'interpretation.json', result)
    print(json.dumps({'complete': True, 'domains': rows}))


if __name__ == '__main__':
    main()
