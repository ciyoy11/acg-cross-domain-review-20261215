"""Freeze public Retail data and generate identical-task three-arm commands."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shlex
import subprocess
import os

from export_tau_maintenance_config import export
from retail_revision_cases import cases


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tau-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--families',nargs='+',default=['dependency','authority','binding','condition','missing_policy','missing_tool','normal','new_user_requirement','continuous_changes'])
    parser.add_argument('--task-limit',type=int,default=0)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    tau=args.tau_root.resolve(); out=args.output.resolve()
    domain=tau/'data/tau2/domains/retail'
    os.environ['TAU2_DATA_DIR']=str(tau/'data')
    from tau2.multilingual.runtime import load_language
    loaded=load_language('en','retail',mode='text')
    tasks=[t.model_dump(mode='json') for t in loaded.tasks]
    effective_hash=loaded.tasks_sha256
    base=set(map(str,json.loads((domain/'split_tasks.json').read_text())['base']))
    ids=[str(t['id']) for t in tasks if str(t['id']) in base and any(
        a['name']=='cancel_pending_order' for a in t.get('evaluation_criteria',{}).get('actions',[]))]
    if args.task_limit: ids=ids[:args.task_limit]
    if not ids: raise ValueError('No cancellation tasks found; inspect task schema')
    out.mkdir(parents=True,exist_ok=False)
    def save(name,value): (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
    save('effective_tasks.json',tasks)
    hashes={name+'_sha256':hashlib.sha256((domain/(name+('.md' if name=='policy' else '.json'))).read_bytes()).hexdigest() for name in ['db','tasks','policy']}
    save('data.json',dict(schema='public-tau-maintenance-data',data_root=str(tau/'data'),domains=dict(retail=hashes)))
    config=json.loads((root/'configs/retail/deepseek-v4-flash.json').read_text())
    for role in ['agent_model','user_model','policy_model']:
        config[role].update(endpoint='https://agi.tongji.edu.cn/v1',requested='openai/DeepSeek-V4.1-Flash',wire_model='DeepSeek-V4.1-Flash',required_returned='DeepSeek-V4.1-Flash',key_env='MODEL_API_KEY')
    config['runtime'].update(max_concurrency=1,task_retries=0)
    save('models.json',config)
    order=[(family,arm) for family in args.families for arm in ['frozen','full','local']]
    random.Random(4966).shuffle(order)
    commands=['#!/usr/bin/env bash','set -euo pipefail', 'cd '+shlex.quote(str(root)),
        'export ACG_TAU_DATA_CONFIG='+shlex.quote(str(out/'data.json')),
        'export MODEL_BASE_URL=https://agi.tongji.edu.cn/v1',
        'export AGENT_MODEL=DeepSeek-V4.1-Flash','export MODEL_THINKING=disabled',
        ': "${MODEL_API_KEY:?Set MODEL_API_KEY in process environment}"']
    for family,arm in order:
        if family in {'new_user_requirement','continuous_changes'}:
            from evolving_retail import scenario as evolving_scenario
            scenario=evolving_scenario(family=='continuous_changes')
        else:
            case=next(c for c in cases() if c['family']==family)
            scenario=export(case)
        scenario['arm']=arm
        name=family+'_'+arm
        save(name+'.json',scenario)
        command=[str(root/'.venv/bin/python'),'-B','scripts/run_tau_retail.py','--condition','acg','--config',str(out/'models.json'),'--maintenance-config',str(out/(name+'.json')),'--output-dir',str(out/name),'--run-name',out.name+'_'+name,'--task-ids',*ids]
        commands.append(shlex.join(command))
        if family in {'new_user_requirement','continuous_changes'}:
            scoring=[str(root/'.venv/bin/python'),'-B','experiments/lambda_pilot/score_evolving_tasks.py',str(out/name/'audits'),'--required-changes','2' if family=='continuous_changes' else '1']
            commands.append(shlex.join(scoring)+' > '+shlex.quote(str(out/name/'constraint_scores.json')))
    (out/'run.sh').write_text('\n'.join(commands)+'\n')
    save('suite.json',dict(task_ids=ids,order=order,tau_commit=subprocess.check_output(['git','-C',str(tau),'rev-parse','HEAD']).decode().strip(),data_hashes=hashes,effective_tasks_sha256=effective_hash,scope='Public-version cancellation tasks with controlled Lambda mutations; not original-paper reproduction',arms=['frozen','full','local']))
    print(json.dumps(dict(output=str(out),tasks=len(ids),conditions=len(order))))


if __name__=='__main__': main()
