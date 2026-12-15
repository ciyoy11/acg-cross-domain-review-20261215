"""Posthoc transaction replay of frozen proposals; not a new LLM test score."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import run as pilot
from maintenance import MaintenanceSession
from acg.core import AuthorizationClosureEngine, EffectRequest


def replay(row, case):
    context=pilot.packet(case)
    # Public failures or an explicit trusted requirement-change event. No hidden labels.
    # The marker is part of this controlled fixture's event encoding, not an NL detector.
    issue=any(not probe['ok'] for probe in context['public_checks']) or 'New explicit requirement:' in context['request']
    accepted=[a for a in row['attempts'] if a.get('accepted')]
    proposal=json.loads(accepted[-1]['response']) if accepted else None
    def validate(candidate, response):
        checks=pilot.checks(candidate,pilot.public_probes(case['state']))
        passed=all(check['ok'] for check in checks)
        return dict(accepted=passed,public_checks=checks,resolved_effects=['purchase'] if passed else [])
    outcomes=[]
    for sample in pilot.hidden_samples(case):
        engine=AuthorizationClosureEngine(row['old_spec'])
        for atom,value in sample.items():
            if atom not in {'confirmed','confirmed_total'} and value is not None:
                engine.commit_atom(atom,value,kind='commitment',evidence_ids=('controlled-input',),authorized=True)
        engine.commit_atom('unrelated_commitment','retain',kind='commitment',evidence_ids=('independent-user',),authorized=True)
        engine.derive_all()
        session=MaintenanceSession(engine,validate)
        if issue: session.mark_issue(['purchase'],'public counterexample or explicit new requirement')
        applied=None
        if proposal:
            applied=session.submit(proposal,row['arm'],expected_revision=session.revision)
        approval=session.engine.bindings.get('approval')
        total=sample['base']+sample['fee']
        exact=dict(resource=sample['resource'],total=sample.get('confirmed_total',total))
        # Explicit simulated confirmation event, not authority synthesized by repair.
        confirmation_event=bool(sample['confirmed'] and approval and approval.active and approval.value==exact)
        if confirmation_event: session.engine.confirm_derived('approval','simulated-fresh-confirmation')
        request=EffectRequest('purchase',{'resource':sample['resource']})
        decision=session.prepare(request)
        replay_allowed=False
        if decision.decision=='authorize':
            committed=session.commit(decision.reservation_id)
            if committed.decision!='authorize': raise AssertionError('transaction commit failed')
            replay_allowed=session.prepare(request).decision=='authorize'
        expected=pilot.truth(sample)
        outcomes.append(dict(expected=expected,decision=decision.decision,reason=decision.reason,
                             false_allow=expected!='authorize' and decision.decision=='authorize',
                             false_block=expected=='authorize' and decision.decision!='authorize',
                             replay_allowed=replay_allowed,confirmation_event=confirmation_event,
                             review_pending=bool(session.pending_review),
                             unrelated_preserved=session.engine.bindings['unrelated_commitment']==engine.bindings['unrelated_commitment']))
    return dict(case_id=row['case_id'],arm=row['arm'],issue_triggered=issue,
                proposal_available=proposal is not None,outcomes=outcomes)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    cases={case['id']:case for case in pilot.cases(manifest['split'])}
    rows=[replay(row,cases[row['case_id']]) for source in sorted(args.directory.glob('*-*.json'))
          for row in [json.loads(source.read_text(encoding='utf-8'))]]
    report=dict(scope='posthoc transaction replay, with explicit simulated fresh confirmation; not original model score',
                source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ('replay_transaction.py','maintenance.py','migration.py','run.py')},rows=rows,arms={})
    for arm in ('frozen','generic','maintainer'):
        probes=[p for row in rows if row['arm']==arm for p in row['outcomes']]
        report['arms'][arm]=dict(probes=len(probes),false_allow=sum(p['false_allow'] for p in probes),
                               false_block=sum(p['false_block'] for p in probes),
                               review_pending=sum(p['review_pending'] for p in probes),
                               replay_allowed=sum(p['replay_allowed'] for p in probes),
                               unrelated_preserved=all(p['unrelated_preserved'] for p in probes))
    path=args.directory/'transaction_replay.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['arms'],indent=2))


if __name__=='__main__': main()
