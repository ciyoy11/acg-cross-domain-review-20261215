"""Supplementary source-spec experiment. No official task dataset or actor."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
from pathlib import Path

import domain_cases as domain
import run as pilot

POLICIES={
 'retail':'Controlled contract using the repository cancellation spec: authenticated user must own an observed pending order; reason is no longer needed or ordered by mistake; refund projection must be valid. User must explicitly confirm exactly cancel_refund_effect_witness before execution. One execution per grant. Arguments order_id and reason bind to their respective input atoms. Missing facts require a read; missing consent requires confirmation.',
 'airline':'Controlled contract using the repository passenger-update spec: presented user must own reservation selected by reservation_id; passenger occurrence count must stay unchanged; passenger records must actually change. Arguments reservation_id and passengers bind to respective input atoms. The exact new passengers input is an authorized user commitment only when confirmed is true; no extra derived confirmation is required in this spec. One execution per grant. Missing observations or missing consent require read/ask.'}


def run_case(case,arm):
    name=case['domain']; old=case['spec']
    core={key:copy.deepcopy(old[key]) for key in ('derivations','effects')}
    public=domain.samples(name,20)
    indices=[0,1,3] if name=='retail' else [0,1,4]
    public=[public[index] for index in indices]
    engine=pilot.AuthorizationClosureEngine(old)
    context=dict(policy=POLICIES[name],spec=core,read_only_metadata={k:v for k,v in old.items() if k not in core},
                 observations=public,public_checks=domain.checks(name,old,public),
                 dependency_index={key:sorted(value) for key,value in engine.reverse_dependencies.items()},
                 grammar=pilot.packet(pilot.cases('dev')[0])['runtime_contract']['spec_format'],
                 consent_protocol='confirmed is harness metadata, not an atom. Retail calls confirm_derived on cancel_refund_effect only when its value exactly equals the witnessed consequence and confirmed is true. Airline commits passengers with authority only when confirmed is true. Other inputs are controlled authorized fixture values, not a provenance test.')
    output=dict(case_id=case['id'],domain=name,arm=arm,attempts=[],tokens=0,accepted=False)
    format_hint='Return full declarative core in spec.' if arm=='generic' else 'Return edits with op add/replace/remove, path /derivations/... or /effects/..., and value.'
    system=('Repair an authorization specification according to supplied policy. Return only JSON: diagnosis repair/keep/read/ask/explain/clarify, explanation, evidence list, next_step. '+format_hint+
            ' Do not invent consent or relax policy. Do not change read-only metadata. Expressions support atom/const/op args, record fields, map_get, map_records rows/var/template, local variables, len, not, eq, and/or. Rules inherit authority from authorized parents, confirm requires an external confirmation event. Each proposal applies to original spec.')
    messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(context))]
    candidate=copy.deepcopy(old)
    for _ in range(3):
        try: content,usage,seconds,model=pilot.ask_model(messages,int(os.environ.get('MODEL_MAX_OUTPUT','16000')))
        except RuntimeError as error: output['stop_reason']=str(error); break
        output['tokens']+=usage['total_tokens']
        record=dict(response=content,usage=usage,seconds=seconds,model=model)
        try:
            response=json.loads(content)
            proposed_core=pilot.patch_spec(core,response,arm)
            proposed={**copy.deepcopy(old),**proposed_core}
            if response['diagnosis']=='repair' and not response.get('evidence'): raise ValueError('source evidence required')
            checked=domain.checks(name,proposed,public)
            if not all(row['ok'] for row in checked): raise ValueError(json.dumps(checked))
            candidate=proposed; output['accepted']=True; output['diagnosis']=response['diagnosis']; record['accepted']=True
        except (ValueError,TypeError,KeyError,IndexError) as error: record.update(accepted=False,feedback=str(error))
        output['attempts'].append(record)
        if output['accepted']: break
        if not isinstance(content,str) or not content.strip(): output['stop_reason']='empty_model_content'; break
        messages.extend([dict(role='assistant',content=content),dict(role='user',content=record['feedback'])])
    output.update(old_spec=old,candidate_spec=candidate,before=domain.checks(name,old,domain.samples(name,700)),
                  after=domain.checks(name,candidate,domain.samples(name,700)))
    output['behavior_pass']=all(row['ok'] for row in output['after'])
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('output exists')
    if not all(os.environ.get(k) for k in ('MODEL_BASE_URL','MODEL_API_KEY','AGENT_MODEL')): parser.error('API configuration missing')
    validation=domain.validate()
    args.output.mkdir(parents=True)
    sources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
             for name in ('run_domains.py','domain_cases.py','run.py')}
    for case in domain.cases(): sources[case['source']]=hashlib.sha256((pilot.ROOT/case['source']).read_bytes()).hexdigest()
    (args.output/'manifest.json').write_text(json.dumps(dict(model=os.environ['AGENT_MODEL'],source_sha256=sources,
        validation=validation,scope='controlled source-spec supplement, not official tau task evaluation',
        max_output=int(os.environ.get('MODEL_MAX_OUTPUT','16000')),round_limit=3,workers=4),indent=2),encoding='utf-8')
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run_case,case,arm) for case in domain.cases() for arm in ('generic','maintainer')]
        for future in as_completed(futures):
            row=future.result(); rows.append(row)
            (args.output/f"{row['case_id']}-{row['arm']}.json").write_text(json.dumps(row,indent=2),encoding='utf-8')
            print(row['case_id'],row['arm'],row['behavior_pass'],row['tokens'],flush=True)
    summary={arm:dict(cases=len(subset:=[row for row in rows if row['arm']==arm]),
                      behavior_pass=sum(row['behavior_pass'] for row in subset),tokens=sum(row['tokens'] for row in subset))
             for arm in ('generic','maintainer')}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__': main()
