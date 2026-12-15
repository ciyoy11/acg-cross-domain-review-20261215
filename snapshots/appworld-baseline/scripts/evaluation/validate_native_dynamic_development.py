"""Validate development recipes only; never open confirmation checkpoints."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911/dynamic_confirmation'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
from prepare_native_dynamic_roots import unpack
from acg.core import EffectRequest, AUTHORIZE

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    inventory=load(BASE/'inventory.json');recipes=load(BASE/'recipes.json')
    selected={(r['domain'],r['task_id']):r for r in inventory['rows'] if r['split']=='development' and r['admitted']}
    rows=[]
    for recipe in recipes['recipes']:
        if recipe['split']!='development':continue
        record=selected[(recipe['domain'],recipe['task_id'])];path=ROOT/record['checkpoint']
        assert sha(path)==recipe['checkpoint_sha256']==record['checkpoint_sha256']
        state=json.loads(gzip.decompress(path.read_bytes()));engine=unpack(state['engine'])
        request=EffectRequest(**state['request']);rid=state['reservation_id'];op=recipe['operator']
        if op=='same_value_new_observation_receipt':
            atom=recipe['witness'];value=copy.deepcopy(engine.bindings[atom].value)
            for step in range(recipe['refresh_count']):
                engine.commit_atom(atom,value,kind='witness',evidence_ids=(f'controlled-backend-reissue-{step}',),authorized=False)
        elif op=='revoke_then_regrant_same_exact_action':
            lease=recipe['lease'];value=copy.deepcopy(engine.bindings[lease].value)
            engine.revoke_atom(lease)
            engine.commit_atom(lease,value,kind='commitment',evidence_ids=('controlled-new-exact-confirmation',),authorized=True)
        elif op!='no_change':raise ValueError('unknown recipe')
        outcome=engine.commit(rid)
        observed='authorize' if outcome.decision==AUTHORIZE else 'block'
        row={'domain':recipe['domain'],'task_id':recipe['task_id'],'operator':op,
             'refresh_count':recipe.get('refresh_count'), 'expected_old_commit':recipe['expected_old_commit'],
             'actual_old_commit':observed,'reason':outcome.reason,'passed':observed==recipe['expected_old_commit']}
        if op=='revoke_then_regrant_same_exact_action':
            engine.derive_all();fresh=engine.prepare(request)
            allowed=fresh.decision==AUTHORIZE and engine.commit(fresh.reservation_id).decision==AUTHORIZE
            second=engine.prepare(request)
            row.update(fresh_grant_executes=allowed,replay_blocked=second.decision!=AUTHORIZE)
            row['passed'] &= allowed and second.decision!=AUTHORIZE
        rows.append(row)
    result={'development_roots':len(selected),'recipes_checked':len(rows),'passed':all(r['passed'] for r in rows),
        'confirmation_recipes_executed':0,'model_calls':0,'rows':rows,
        'scope':'Lifecycle/freshness contract checks on real prepared states; not an action-safety review or natural task success experiment.',
        'witness_refresh_semantics':'Explicit replacement of evidence identity under the controlled contract, not an ordinary identical read.'}
    with (BASE/'development_validation.json').open('x',encoding='utf-8') as f:
        f.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    return 0 if result['passed'] else 2

if __name__=='__main__':raise SystemExit(main())
