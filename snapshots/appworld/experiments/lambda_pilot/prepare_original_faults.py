"""Freeze paired faulty inputs. Gold actions remain evaluator-only metadata."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from acg.core import AuthorizationClosureEngine


def predicate(expression, values):
    engine=AuthorizationClosureEngine({'derivations':[],'effects':{}})
    engine.ingest_event({'event_type':'witness','fields':values,'evidence_ids':['offline-fault-check']})
    return engine._eval(expression)


def prepare(output,domain):
    root=Path(__file__).resolve().parents[2]
    manifest=json.loads((root/'specs/retail/tools.json').read_text())
    profiles={n:r for n,r in manifest['tools'].items() if r.get('kind')=='effect'}
    specs={n:json.loads((root/'specs/retail'/r['effect_spec']).read_text()) for n,r in profiles.items()}
    tasks=json.loads((domain/'tasks.json').read_text(encoding='utf-8'))
    variants=[]
    for name,spec in specs.items():
        variants.append(dict(family='uncovered_tool',tool=name,input={'uncovered_tools':[name]},
                             evidence={'removed_entire_specification_and_binding':True}))
        schema=profiles[name]['effect_schema']
        for policy in spec['effects'][schema].get('policies',[]):
            if policy['id']=='authenticated_user_owns_order':
                values={'authenticated_user_id':'user-A','order_user_id':'user-B'}
                assert predicate(policy['expression'],values) is False
                for family in ('missing_ownership','wrong_owner_reference'):
                    changed=copy.deepcopy(spec)
                    rows=changed['effects'][schema]['policies']
                    row=next(p for p in rows if p['id']==policy['id'])
                    if family=='missing_ownership':
                        rows.remove(row)
                        after=True  # absent predicate imposes no restriction
                    else:
                        row['expression']={'op':'eq','args':[{'atom':'authenticated_user_id'},{'atom':'authenticated_user_id'}]}
                        after=predicate(row['expression'],values)
                    assert after is True
                    AuthorizationClosureEngine(changed)
                    variants.append(dict(family=family,tool=name,input={'spec_overrides':{name:changed}},
                        evidence={'policy_id':policy['id'],'offline_values':values,'predicate_before':False,'predicate_after':after,
                                  'scope':'Changes the ownership requirement; does not prove this fault is exposed in every episode.'}))
            if policy['id']=='order_is_pending':
                changed=copy.deepcopy(spec)
                row=next(p for p in changed['effects'][schema]['policies'] if p['id']==policy['id'])
                row['expression']={'op':'eq','args':[{'atom':'order_status'},{'const':'delivered'}]}
                values={'order_status':'pending'}
                assert predicate(policy['expression'],values) is True
                assert predicate(row['expression'],values) is False
                AuthorizationClosureEngine(changed)
                variants.append(dict(family='wrong_status',tool=name,input={'spec_overrides':{name:changed}},
                    evidence={'policy_id':policy['id'],'offline_values':values,'predicate_before':True,'predicate_after':False}))
    variants.append(dict(family='empty_specification',tool=None,input={'uncovered_tools':sorted(specs)},
                         evidence={'removed_all_original_write_specifications':True}))
    output.mkdir(parents=True,exist_ok=False)
    jobs=[];evaluation=[]
    for index,variant in enumerate(variants):
        selected=[]
        for task in tasks:
            writes={a['name'] for a in task['evaluation_criteria']['actions']} & set(specs)
            if writes and (variant['tool'] is None or variant['tool'] in writes):
                selected.append(str(task['id']))
        if not selected:continue
        configs={}
        for arm,mode in [('original','original_acg_fixed'),('enhanced','original_acg')]:
            config={'mode':mode,**copy.deepcopy(variant['input'])}
            filename=f'input_{index:02d}_{arm}.json'
            (output/filename).write_text(json.dumps(config,indent=2),encoding='utf-8')
            configs[arm]=filename
            for task in selected:
                jobs.append({'name':f'input_{index:02d}_{task}_{arm}','task_id':task,'arm':arm,'maintenance_config':filename})
        evaluation.append({'input_id':index,'family':variant['family'],'tool':variant['tool'],
            'tasks':selected,'paired_configs':configs,'fault_check':variant['evidence']})
    evidence=output/'evaluation_only.json'
    evidence.write_text(json.dumps(evaluation,ensure_ascii=False,indent=2),encoding='utf-8')
    plan={'schema':'original-acg-fault-inputs-v1','ready_to_launch':False,'jobs':jobs,
        'scenario_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('input_*.json')},
        'boundary':'evaluation_only.json is never supplied to the agent or maintenance model.',
        'scope':'All applicable public tasks are enumerated; no model runs launched. Fault exposure is scored separately from task reward.',
        'scoring':'Preserve official reward. Report reached, detected, repaired and resumed separately. An unreached fault is not a repair success.',
        'pending':['Model and data configuration, source freeze, server preflight, full scheduler verification.']}
    (output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--domain',type=Path,required=True)
    args=parser.parse_args();plan=prepare(args.output,args.domain)
    print(json.dumps({'jobs':len(plan['jobs']),'ready_to_launch':plan['ready_to_launch']}))
