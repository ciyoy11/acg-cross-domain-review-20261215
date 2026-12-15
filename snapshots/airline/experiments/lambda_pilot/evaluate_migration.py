"""Replay saved model proposals through state migration, without further API calls."""
import argparse
import copy
import json
import hashlib
from pathlib import Path

import run as pilot
from migration import migrate
from acg.core import AuthorizationClosureEngine, EffectRequest


def evaluate(row, case):
    engine = AuthorizationClosureEngine(row['old_spec'])
    state = case['state']
    for atom, value in state.items():
        if atom not in {'confirmed', 'confirmed_total'} and value is not None:
            engine.commit_atom(atom, value, kind='commitment', evidence_ids=('controlled-input',), authorized=True)
    engine.commit_atom('unrelated_commitment', 'retain', kind='commitment', evidence_ids=('independent-user',), authorized=True)
    engine.derive_all()
    approval = engine.bindings.get('approval')
    total = None if state.get('base') is None or state.get('fee') is None else state['base'] + state['fee']
    if state['confirmed'] and approval and approval.active and approval.value == {'resource':state['resource'], 'total':state.get('confirmed_total', total)}:
        engine.confirm_derived('approval', 'prior-authenticated-confirmation')
    request = EffectRequest('purchase', {'resource':state['resource']})
    pending = engine.prepare(request) if 'purchase' in engine.spec.get('effects', {}) else None
    before = copy.deepcopy(engine.bindings['unrelated_commitment'])
    original_state = copy.deepcopy(engine.__dict__)
    revised, audit = migrate(engine, row['candidate_spec'])
    record = dict(case_id=row['case_id'], arm=row['arm'], accepted=row['accepted'], audit=audit,
                  unrelated_preserved=revised.bindings['unrelated_commitment']==before,
                  live_original_unchanged=engine.__dict__==original_state,
                  changed_approval_authorized=bool(revised.bindings.get('approval') and revised.bindings['approval'].authorized),
                  pending_cancelled=bool(pending and pending.reservation_id in audit['cancelled_reservations']))
    record['fresh_candidate_current_state_checks'] = pilot.checks(row['candidate_spec'], [state])
    if 'purchase' in revised.spec.get('effects', {}):
        # Ask what remains permitted BEFORE any renewed user confirmation.
        result = revised.prepare(request)
        record['after_migration_decision'] = result.decision
        record['after_migration_reason'] = result.reason
    else:
        record['after_migration_decision'] = 'unsupported'
    record['affected_approval_not_reused'] = ('approval' not in audit['affected_atoms'] or not record['changed_approval_authorized'])
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    cases = {case['id']:case for case in pilot.cases(manifest['split'])}
    rows=[]
    for path in sorted(args.directory.glob('*-*.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        rows.append(evaluate(row, cases[row['case_id']]))
    output=args.directory/'migration_evaluation.json'
    source_hashes={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('evaluate_migration.py','migration.py','run.py')}
    output.write_text(json.dumps(dict(scope='posthoc controlled state replay, not a natural agent episode',
                                     source_sha256=source_hashes,rows=rows),indent=2),encoding='utf-8')
    print(f'{len(rows)} saved proposals replayed; {output.resolve()}')


if __name__ == '__main__': main()
