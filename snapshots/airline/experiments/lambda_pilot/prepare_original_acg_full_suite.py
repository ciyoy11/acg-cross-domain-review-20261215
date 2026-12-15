"""Inventory full public Retail evaluation using original ACG as the baseline.

Preparation only: no model calls, no runnable job submission until integration
and equivalence gates have evidence. Gold actions stay in evaluation metadata.
"""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(output,domain):
    root=Path(__file__).resolve().parents[2]
    tasks=json.loads((domain/'tasks.json').read_text(encoding='utf-8'))
    splits=json.loads((domain/'split_tasks.json').read_text(encoding='utf-8'))
    manifest=json.loads((root/'specs/retail/tools.json').read_text(encoding='utf-8'))
    effects={name:row for name,row in manifest['tools'].items() if row.get('kind')=='effect'}
    ids=[str(t['id']) for t in tasks]
    if len(set(ids))!=len(ids) or set(ids)!=set(splits['base']):raise ValueError('Task IDs and base split differ')
    specs={name:json.loads((root/'specs/retail'/row['effect_spec']).read_text(encoding='utf-8')) for name,row in effects.items()}
    protected=[root/'specs/retail/tools.json',root/'specs/retail/recovery.json',
        root/'src/acg/core.py',root/'src/acg/adapter.py',root/'src/acg/session.py']
    protected.extend(root/'specs/retail'/row['effect_spec'] for row in effects.values())
    clean=[];evaluation=[]
    for task in tasks:
        tid=str(task['id'])
        for arm in ['original_acg','original_acg_with_maintenance']:
            clean.append({'name':f'clean_{tid}_{arm}','task_id':tid,'arm':arm,
                          'maintenance_config':None if arm=='original_acg' else 'enhanced_config.json',
                          'initial_specification':'original_repository_specs','task_modified':False})
        writes=sorted({a['name'] for a in (task.get('evaluation_criteria') or {}).get('actions',[])} & effects.keys())
        evaluation.append({'task_id':tid,'split':[k for k in ['train','test'] if tid in splits[k]],
            'reference_write_tools':writes,
            'coverage_removal_candidates':writes,
            'policy_mutation_candidates':{name:[p['id'] for p in specs[name]['effects'][effects[name]['effect_schema']].get('policies',[])] for name in writes},
            'fault_variants_frozen':False})
    data={'schema':'original-acg-full-retail-preparation-v1','ready_to_launch':False,
        'task_count':len(tasks),'clean_job_count':len(clean),'trials_per_job':1,
        'scope':'Full task coverage first; one trial does not establish statistical non-inferiority.',
        'splits':{k:len(v) for k,v in splits.items()},'jobs':clean,
        'protected_original_sha256':{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in protected},
        'data_sha256':{name:hashlib.sha256((domain/name).read_bytes()).hexdigest() for name in ['db.json','policy.md','tasks.json','split_tasks.json']},
        'scoring':{'primary':'Unmodified official task reward, aggregated as pass rate.',
            'disputes':'Separate evidence-based diagnostics, never overwrite official reward.',
            'maintenance':'Detection, accepted repair, resumed native execution, lawful subrequirement completion, unnecessary revisions, safety probes and costs reported separately.',
            'termination':'A clarification question is not immediate task failure; continue the user response under the same episode budget. Output/provider failures remain separately recorded.'},
        'pending_gates':['Attach maintenance to the original execution path without replacing existing tool connections or specs.',
            'Verify all seven existing write tools retain original decisions, disclosures and state handling when no revision is applied.',
            'Support actual coverage extension without hidden handwritten target mappings; document the boundary separately from rule-only repair.',
            'Freeze applicable fault variants and demonstrate they change the intended requirement before model evaluation.',
            'Verify failure recording, continuation, scoring and current model/API configuration before server launch.'],
        'baseline_definition':'Original ACG factory, no maintenance factory. Not the prior generated-format fixed-Lambda baseline.',
        'evaluation_metadata_boundary':'Reference actions and selected fault locations are for experiment construction/scoring only; never input to actor/proposer/reviewer.'}
    output.mkdir(parents=True,exist_ok=False)
    (output/'plan.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'enhanced_config.json').write_text(json.dumps({'mode':'original_acg','arm':'full'},indent=2),encoding='utf-8')
    (output/'evaluation_only_inventory.json').write_text(json.dumps(evaluation,ensure_ascii=False,indent=2),encoding='utf-8')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--domain',type=Path,required=True)
    a=p.parse_args();data=prepare(a.output,a.domain)
    print(json.dumps({k:data[k] for k in ['ready_to_launch','task_count','clean_job_count','splits']}))
