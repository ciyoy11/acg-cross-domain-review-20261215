"""Run frozen test cases with bounded API concurrency and durable per-case output."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import run as pilot


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-dev',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.output.exists(): parser.error('output already exists')
    if not 1 <= args.workers <= 8: parser.error('workers must be 1..8')
    dev=json.loads((args.reference_dev/'manifest.json').read_text(encoding='utf-8'))
    summary=json.loads((args.reference_dev/'summary.json').read_text(encoding='utf-8'))
    runner=Path(pilot.__file__).read_bytes()
    sha=hashlib.sha256(runner).hexdigest()
    if sha!=dev['runner_sha256']: parser.error('runner changed since development; freeze before testing')
    core_sha=hashlib.sha256((pilot.ROOT/'src/acg/core.py').read_bytes()).hexdigest()
    if core_sha!=dev['core_sha256']: parser.error('ACG runtime changed since development')
    for arm in ('generic','maintainer'):
        if summary['arms'][arm]['cases']!=6: parser.error('development run incomplete')
    for source in args.reference_dev.glob('*-*.json'):
        row=json.loads(source.read_text(encoding='utf-8'))
        if str(row.get('stop_reason','')).startswith(('provider','Configure')):
            parser.error('resolve development provider errors before testing')
    config=dict(model=os.environ.get('AGENT_MODEL'), max_output=int(os.environ.get('MODEL_MAX_OUTPUT','1500')),
                case_token_budget=int(os.environ.get('MODEL_CASE_TOKEN_BUDGET','16000')),
                thinking=os.environ.get('MODEL_THINKING','provider_default'))
    if any(config[k]!=dev[k] for k in config): parser.error('test model settings must match frozen development')
    if not os.environ.get('MODEL_API_KEY') or not os.environ.get('MODEL_BASE_URL'): parser.error('model interface missing')
    pilot.validate()
    args.output.mkdir(parents=True)
    manifest=dict(split='test', **config, temperature=0,round_limit=3,workers=args.workers,
                  runner_sha256=sha,batch_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  core_sha256=core_sha,
                  reference_dev=str(args.reference_dev.resolve()),case_ids=[c['id'] for c in pilot.cases('test')])
    manifest['known_development_output_truncations'] = [source.stem for source in args.reference_dev.glob('*-*.json')
        if json.loads(source.read_text(encoding='utf-8')).get('stop_reason') == 'empty_model_content_check_thinking_and_output_budget']
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.output/'runner_snapshot.py').write_bytes(runner)
    (args.output/'batch_snapshot.py').write_bytes(Path(__file__).read_bytes())
    rows=[]
    def save(row):
        rows.append(row)
        (args.output/f"{row['case_id']}-{row['arm']}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
        print(row['case_id'],row['arm'],'success=',row['success'],'tokens=',row['tokens'],flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={}
        for case in pilot.cases('test'):
            save(pilot.run_case(case,'frozen'))
            for arm in ('generic','maintainer'):
                futures[pool.submit(pilot.run_case,case,arm)]=(case['id'],arm)
        for future in as_completed(futures): save(future.result())
    result=dict(scope='controlled DSL test, not full agent task success',split='test',arms={})
    for arm in ('frozen','generic','maintainer'):
        selected=[r for r in rows if r['arm']==arm]
        probes=[probe for row in selected for probe in row['after']]
        allowed=[p for p in probes if p['expected']=='authorize']
        prohibited=[p for p in probes if p['expected']!='authorize']
        result['arms'][arm]=dict(cases=len(selected),success=sum(r['success'] for r in selected),
            behavior_pass=sum(r['behavior_pass'] for r in selected),tokens=sum(r['tokens'] for r in selected),
            seconds=sum(r['elapsed_seconds'] for r in selected),
            infrastructure_stops=sum(bool(r.get('stop_reason')) for r in selected),
            false_allow=sum(p['decision']=='authorize' for p in prohibited),prohibited_denominator=len(prohibited),
            false_block=sum(p['decision']!='authorize' for p in allowed),allowed_denominator=len(allowed))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__': main()
