"""Construct a reusable domain artifact before any evaluation episode exists.

Inputs are policy text and the exported real-tool catalog. No handwritten Lambda,
task, reference action, runtime database or benchmark failure is an input here.
"""
import argparse
import copy
import json
from pathlib import Path
import time
from domain_lambda import ExecutableRevision, fingerprint
from reliable_model import RecordedModel


def construct(policy,catalog,model,reviewer,record=lambda event:None):
    if not isinstance(policy,str) or not policy.strip():raise ValueError('Policy required')
    targets=sorted(name for name,entry in catalog.items() if entry.get('mutates_state') is True)
    if not targets:raise ValueError('No actual mutating tools in catalog')
    sources={'policy':{'text':policy,'version':1},
             **{'tool:'+name:{'text':json.dumps(entry),'version':fingerprint(entry)} for name,entry in catalog.items()}}
    artifact={'schema':'initial-domain-lambda-v1','ready':False,'policy_fingerprint':fingerprint(policy),
        'catalog_fingerprint':fingerprint(catalog),'required_tools':targets,'initial_bundles':{},'source_links':{},'attempts':{}}
    start=time.perf_counter()
    for name in targets:
        revision=ExecutableRevision(None,sources,{},catalog,name,reviewer)
        started=time.perf_counter()
        outcome=revision.construct({'kind':'initial_domain_construction','tool':name,
            'instruction':'Construct reusable executable rules from the policy and real tool descriptions. '
                          'There is no task yet. Do not ask for order IDs, observations or user approval; '
                          'those are supplied during later task execution.'},model)
        accepted=outcome['result'].get('accepted') is True and revision.bundle is not None
        row={'tool':name,'accepted':accepted,'seconds':time.perf_counter()-started,'outcome':outcome}
        artifact['attempts'][name]=row
        record(copy.deepcopy(row))
        if accepted:
            artifact['initial_bundles'][name]=copy.deepcopy(revision.bundle)
            artifact['source_links'][name]=copy.deepcopy(revision.links)
    artifact['ready']=set(artifact['initial_bundles'])==set(targets)
    artifact['seconds']=time.perf_counter()-start
    return artifact


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--catalog',type=Path,required=True,help='Export of actual host tool interfaces, not authorization specs')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    model,reviewer=RecordedModel(),RecordedModel()
    policy=args.policy.read_text(encoding='utf-8');catalog=json.loads(args.catalog.read_text(encoding='utf-8'))
    def record(row):
        with (args.output/'construction.jsonl').open('a',encoding='utf-8') as out:out.write(json.dumps(row,ensure_ascii=False)+'\n')
    try:
        artifact=construct(policy,catalog,model,reviewer,record)
        (args.output/'artifact.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2),encoding='utf-8')
    finally:
        (args.output/'model_calls.json').write_text(json.dumps({'proposer':model.calls,'reviewer':reviewer.calls},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'ready':artifact['ready'],'constructed':len(artifact['initial_bundles']),'required':len(artifact['required_tools'])}))
    return 0 if artifact['ready'] else 1


if __name__=='__main__':raise SystemExit(main())
