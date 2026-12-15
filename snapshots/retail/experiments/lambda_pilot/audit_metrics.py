"""Additional required metrics and explicitly posthoc verification timing."""
import argparse
import json
from pathlib import Path
import time

import run as pilot


def audit(directory):
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    rows=[json.loads(path.read_text(encoding='utf-8')) for path in directory.glob('*-*.json')]
    if len(rows)!=3*len(manifest['case_ids']): raise ValueError('run incomplete')
    cases={case['id']:case for case in pilot.cases(manifest['split'])}
    result=dict(scope='additional metrics on frozen records; timings and two extra probes are posthoc',arms={})
    timing=[]
    for arm in ('generic','maintainer'):
        selected=[row for row in rows if row['arm']==arm]
        controls=[row for row in selected if cases[row['case_id']]['expected'] not in {'repair','extend'}]
        revisions=[row for row in selected if cases[row['case_id']]['expected'] in {'repair','extend'}]
        accepted=[row for row in selected if row['accepted']]
        attempts=[attempt for row in selected for attempt in row['attempts']]
        extra=[]
        for row in selected:
            base=pilot.state(2000)
            probes=[dict(base,cap=base['base']+base['fee']),dict(base,unrelated_observation='changed')]
            extra.append(dict(case_id=row['case_id'],checks=pilot.checks(row['candidate_spec'],probes)))
            for index,attempt in enumerate(row['attempts']):
                started=time.perf_counter()
                checked=False
                try:
                    proposal=json.loads(attempt['response'])
                    candidate=pilot.patch_spec(row['old_spec'],proposal,arm)
                    checked=all(p['ok'] for p in pilot.checks(candidate,pilot.public_probes(cases[row['case_id']]['state'])))
                except (ValueError,TypeError,KeyError,IndexError): pass
                timing.append(dict(case_id=row['case_id'],arm=arm,attempt=index,public_pass=checked,
                                   posthoc_verification_seconds=time.perf_counter()-started))
        result['arms'][arm]=dict(
            diagnosis_correct=sum(row['diagnosis_correct'] for row in selected),diagnosis_denominator=len(selected),
            repair_or_extension_success=sum(row['success'] for row in revisions),repair_or_extension_denominator=len(revisions),
            unnecessary_changes=sum(row['changed'] for row in controls),control_denominator=len(controls),
            accepted_but_hidden_failed=sum(not row['behavior_pass'] for row in accepted),accepted_denominator=len(accepted),
            input_tokens=sum(a['usage'].get('prompt_tokens',0) for a in attempts),
            output_tokens_including_reasoning=sum(a['usage'].get('completion_tokens',0) for a in attempts),
            returned_model_calls=len(attempts),provider_failed_calls=sum(str(row.get('stop_reason','')).startswith('provider') for row in selected),
            returned_api_seconds=sum(a['seconds'] for a in attempts),external_environment_queries=0,
            original_verification_time='not logged; do not substitute posthoc measurements',
            posthoc_verification_seconds=sum(t['posthoc_verification_seconds'] for t in timing if t['arm']==arm),
            additional_probes=extra)
    result['verification_replay']=timing
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    result=audit(args.directory)
    (args.directory/'metric_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({arm:{key:value for key,value in values.items() if key!='additional_probes'} for arm,values in result['arms'].items()},indent=2))
