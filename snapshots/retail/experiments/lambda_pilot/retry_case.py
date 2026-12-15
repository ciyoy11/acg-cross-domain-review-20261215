"""One explicitly requested rerun using the original frozen runner and settings."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import run  # Initialize the checkout's core import path before loading snapshot.


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--original-run',type=Path,required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--arm',choices=['generic','maintainer'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('output exists; original and rerun records must be preserved')
    manifest=json.loads((args.original_run/'manifest.json').read_text(encoding='utf-8'))
    snapshot=args.original_run/'runner_snapshot.py'
    if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=manifest['runner_sha256']: parser.error('snapshot checksum mismatch')
    if hashlib.sha256((run.ROOT/'src/acg/core.py').read_bytes()).hexdigest()!=manifest['core_sha256']: parser.error('core changed since original run')
    if os.environ.get('AGENT_MODEL')!=manifest['model']: parser.error('use original model')
    for env,field in [('MODEL_MAX_OUTPUT','max_output'),('MODEL_CASE_TOKEN_BUDGET','case_token_budget')]:
        os.environ[env]=str(manifest[field])
    if manifest['thinking']=='provider_default': os.environ.pop('MODEL_THINKING',None)
    else: os.environ['MODEL_THINKING']=manifest['thinking']
    if not os.environ.get('MODEL_BASE_URL') or not os.environ.get('MODEL_API_KEY'): parser.error('API configuration missing')
    loader=importlib.util.spec_from_file_location('original_frozen_runner',snapshot)
    frozen=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(frozen)
    case=next((case for case in frozen.cases(manifest['split']) if case['id']==args.case),None)
    if case is None: parser.error('case not in original run')
    original_path=args.original_run/f'{args.case}-{args.arm}.json'
    original=json.loads(original_path.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True)
    (args.output/'manifest.json').write_text(json.dumps(dict(
        scope='explicit single-case rerun; does not replace original batch',
        created_utc=datetime.now(timezone.utc).isoformat(),original_run=str(args.original_run.resolve()),
        original_record_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
        runner_sha256=manifest['runner_sha256'],core_sha256=manifest['core_sha256'],
        model=manifest['model'],case_id=args.case,arm=args.arm,
        max_output=manifest['max_output'],round_limit=manifest['round_limit'],
        case_token_budget=manifest['case_token_budget'],thinking=manifest['thinking'],
        original_stop_reason=original.get('stop_reason')),indent=2),encoding='utf-8')
    row=frozen.run_case(case,args.arm)
    (args.output/'retry_result.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({key:row.get(key) for key in ['case_id','arm','accepted','diagnosis','changed','behavior_pass','success','tokens','elapsed_seconds','stop_reason']},indent=2),flush=True)


if __name__=='__main__': main()
