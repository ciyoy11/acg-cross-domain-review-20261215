"""Prepare trace-grounded native proof checkpoints and held-out event recipes.

No free-text permission extraction, no model calls, and no safety-review labels.
Current preparation validates checkpoint replay; multi-action/group composition
and end-to-end continuation evaluation remain separate admission stages.
"""
import copy
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
OLD=ROOT/'results/mechanism/attribution_20260910'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation'),str(ROOT/'repos/tau2-bench-runner/src')]
os.environ.update(TAU2_DATA_DIR=str(ROOT/'repos/tau2-bench-verified/data'),LITELLM_LOCAL_MODEL_COST_MAP='True',
    CUSTOM_TIKTOKEN_CACHE_DIR=str(ROOT/'tmp/tau_tokenizer_cache'),LOGURU_LEVEL='ERROR')
from acg.core import AuthorizationClosureEngine, Binding, GroupGrant, AUTHORIZE
from audit_attribution_exposure import replay_as

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def new(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def blocked(*a,**kw):raise RuntimeError('network prohibited in dynamic preparation')

def pack(engine):
    assert not engine.groups, 'native group checkpoint requires a separate capture path'
    return {'spec':copy.deepcopy(engine.spec), 'bindings':{k:asdict(v) for k,v in engine.bindings.items()},
        'atom_versions':copy.deepcopy(engine.atom_versions),'group_versions':copy.deepcopy(engine.group_versions),
        'remaining_budget':copy.deepcopy(engine.remaining_budget),'reserved_budget':copy.deepcopy(engine.reserved_budget),
        'reservations':copy.deepcopy(engine.reservations),'event_log':copy.deepcopy(engine.event_log),
        'reservation_counter':engine._reservation_counter}

def unpack(value):
    engine=AuthorizationClosureEngine(value['spec'])
    for name,row in value['bindings'].items():
        b=copy.deepcopy(row)
        for k in ['evidence_ids','authority_sources','parents']:b[k]=tuple(b[k])
        b['parent_versions']=tuple(tuple(x) for x in b['parent_versions'])
        engine.bindings[name]=Binding(**b)
    for field in ['atom_versions','group_versions','remaining_budget','reserved_budget','reservations','event_log']:
        setattr(engine,field,copy.deepcopy(value[field]))
    engine._reservation_counter=value['reservation_counter']
    return engine

def capture(sim,domain):
    original=AuthorizationClosureEngine.prepare;captured=[]
    def inspect(engine,request):
        result=original(engine,request)
        schema=engine.spec['effects'][request.schema_id]
        if not captured and result.decision==AUTHORIZE and schema.get('consumption_binding')=='exact_arguments':
            captured.append({'engine':pack(engine),'request':asdict(request),'reservation_id':result.reservation_id,
                             'effect_schema':request.schema_id,'proof':copy.deepcopy(result.proof)})
        return result
    with patch.object(AuthorizationClosureEngine,'prepare',inspect):
        reference=replay_as(sim,domain,'full')
    if not reference['visible_equivalent']:return None,'reference_replay_mismatch'
    if not captured:return None,'no_prepared_native_write'
    # JSON roundtrip is checked, not just a Python in-memory copy.
    root=json.loads(json.dumps(captured[0]));restored=unpack(root['engine'])
    assert restored.commit(root['reservation_id']).decision==AUTHORIZE
    return root,None

def main():
    socket.socket.connect=blocked;socket.create_connection=blocked
    selection=load(OLD/'selection.json');out=BASE/'dynamic_confirmation'
    if (out/'commitment.json').exists():raise FileExistsError('dynamic preparation already frozen')
    new(out/'commitment.json',{'selection_sha256':sha(OLD/'selection.json'),
        'source_audit_sha256':sha(BASE/'cpu/summary.json'),'capture_code_sha256':sha(Path(__file__)),
        'core_sha256':sha(ROOT/'src/acg/core.py'),
        'recipe_grid':{'development_refresh_counts':[1,2],'confirmation_refresh_counts':[3,5],
                       'shared_negative_control':0},
        'selection_uses_reward_or_safety':False,'model_calls':0,'safety_review_started':False})
    inventory=[];recipes=[];cache={}
    for domain_cell in selection['cells']:
        domain=domain_cell['domain']
        for split in ['development','confirmation']:
            for task_id in domain_cell[split]:
                audited=load(BASE/'cpu/rows'/domain/(task_id+'.json'))
                row={'domain':domain,'task_id':task_id,'split':split,'source':audited['source'],
                     'source_sha256':audited['source_sha256']}
                if not audited['reference']['visible_equivalent']:
                    row.update(admitted=False,reason='reference_replay_mismatch');inventory.append(row);continue
                source=ROOT/audited['source'];assert sha(source)==audited['source_sha256']
                if str(source) not in cache:
                    cache[str(source)]={str(s['task_id']):{'task_id':str(s['task_id']),'messages':s['messages']}
                                        for s in load(source)['simulations']}
                root,reason=capture(cache[str(source)][task_id],domain)
                if root is None:
                    row.update(admitted=False,reason=reason);inventory.append(row);continue
                path=out/'roots'/split/domain/(task_id+'.json.gz');path.parent.mkdir(parents=True,exist_ok=True)
                root.update(source=row['source'],source_sha256=row['source_sha256'],
                    disclosure='Snapshot after recorded bound confirmation and before execution; not an independently reviewed safety label.')
                with path.open('xb') as f:
                    f.write(gzip.compress(json.dumps(root,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
                schema=root['engine']['spec']['effects'][root['effect_schema']]
                proof_atoms=root['proof']['binding_versions']
                witnesses=sorted(k for k in proof_atoms if root['engine']['bindings'][k]['kind']=='witness')
                row.update(admitted=True,checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),
                           effect_schema=root['effect_schema'],proof_atoms=len(proof_atoms),witness_count=len(witnesses))
                inventory.append(row)
                common={'domain':domain,'task_id':task_id,'split':split,'checkpoint_sha256':sha(path),
                        'original_arguments_unchanged':True,'source_authority_not_inferred_from_text':True}
                recipes.append({**common,'operator':'no_change','expected_old_commit':'authorize','refresh_count':0})
                if witnesses:
                    for count in ([1,2] if split=='development' else [3,5]):
                        recipes.append({**common,'operator':'same_value_new_observation_receipt','witness':witnesses[0],
                            'refresh_count':count,'expected_old_commit':'block',
                            'fresh_prepare_after_rederivation':'measure separately; may or may not need new consequence approval'})
                recipes.append({**common,'operator':'revoke_then_regrant_same_exact_action',
                    'lease':schema['consumption_atom'],'expected_old_commit':'block',
                    'new_grant_has_independent_single_use_budget':True})
    new(out/'inventory.json',{'rows':inventory,'planned_roots':32,'admitted_checkpoints':sum(r['admitted'] for r in inventory),
        'historically_exposed_task_roots':True,'not_all_roots_are_eligible':True})
    new(out/'recipes.json',{'recipes':recipes,'labels_source':'Explicit lifecycle/freshness contract, not ACG predictions.',
        'prepared_not_executed':True,'group_multi_action_composition_ready':False,
        'natural_task_success_measured':False,'safety_review_started':False})
    print(json.dumps({'planned_roots':32,'admitted':sum(r['admitted'] for r in inventory),'recipes':len(recipes),
                      'missing':[{'domain':r['domain'],'task_id':r['task_id'],'reason':r['reason']} for r in inventory if not r['admitted']]}))

if __name__=='__main__':main()
