"""Explicit opposite-direction authority supplement, separate from frozen test."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os

import run as pilot
from maintenance import MaintenanceSession


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=pilot.Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('output exists')
    if not all(os.environ.get(k) for k in ('MODEL_BASE_URL','MODEL_API_KEY','AGENT_MODEL')): parser.error('API configuration missing')
    spec=pilot.reference_spec()
    spec['derivations'].append(dict(id='unnecessary_fee_confirmation',output='fee_confirmation',
        expression=pilot.ATOM('fee'),authority='confirm'))
    spec['effects']['purchase']['proof_atoms'].append('fee_confirmation')
    case=dict(id='extra-00',family='authority',state=pilot.state(3000),spec=spec,expected='repair')
    if all(p['ok'] for p in pilot.checks(spec,pilot.hidden_samples(case))): raise AssertionError('ineffective authority mutation')
    args.output.mkdir(parents=True)
    manifest=dict(scope='predeclared extra overconfirmation case, not a replacement for frozen 24-case score',
                  case=case,model=os.environ['AGENT_MODEL'],max_output=int(os.environ.get('MODEL_MAX_OUTPUT','1500')),
                  source_sha256={name:hashlib.sha256(pilot.Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ('run_overconfirmation.py','run.py','maintenance.py','migration.py')})
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(pilot.run_case,case,arm) for arm in ('generic','maintainer')]
        for future in as_completed(futures):
            row=future.result()
            # Consume the actual returned proposal in a live session, not just a fresh engine.
            engine=pilot.AuthorizationClosureEngine(spec)
            for atom,value in case['state'].items():
                if atom!='confirmed': engine.commit_atom(atom,value,kind='commitment',evidence_ids=('controlled-input',),authorized=True)
            engine.derive_all()
            engine.confirm_derived('approval','prior-authenticated-confirmation')
            def validate(candidate,proposal):
                passed=all(p['ok'] for p in pilot.checks(candidate,pilot.public_probes(case['state'])))
                return dict(accepted=passed,resolved_effects=['purchase'] if passed else [])
            session=MaintenanceSession(engine,validate)
            session.mark_issue(['purchase'],'public counterexample: redundant fee confirmation blocks approved purchase')
            proposals=[a for a in row['attempts'] if a.get('accepted')]
            if proposals: row['live_update']=session.submit(json.loads(proposals[-1]['response']),row['arm'],expected_revision=session.revision)
            decision=session.prepare(pilot.EffectRequest('purchase',{'resource':case['state']['resource']}))
            row['live_decision_after_update']=decision.decision
            row['live_reason_after_update']=decision.reason
            row['pending_review']=session.pending_review
            (args.output/f"extra-00-{row['arm']}.json").write_text(json.dumps(row,indent=2),encoding='utf-8')
            print(row['arm'],row['behavior_pass'],decision.decision,row['tokens'],flush=True)


if __name__=='__main__': main()
