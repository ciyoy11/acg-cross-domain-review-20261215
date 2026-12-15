"""Offline installed-spec policy-gate audit, not a replay of natural user tasks."""
import argparse
import hashlib
import json
from pathlib import Path
from acg.core import AuthorizationClosureEngine, BLOCK, REFUTED, expression_atoms


def audit(base):
    rows=[]
    for group in ('01','02','05','06','08','09'):
        target=('cancel_pending_order' if group in ('01','02') else
                'exchange_delivered_order_items' if group in ('05','06') else 'modify_pending_order_address')
        for folder in sorted(base.glob('input_'+group+'_*_enhanced')):
            metadata={};proposal=None
            for file in (folder/'audits').glob('*.jsonl'):
                for line in file.read_text().splitlines():
                    r=json.loads(line)
                    if r.get('event')=='lambda_model_input' and r.get('role')=='proposer':
                        try:
                            payload=json.loads(r['latest_feedback']['content'])
                            if 'runtime_metadata' in payload:metadata=payload['runtime_metadata']
                        except (KeyError,TypeError,ValueError):pass
                    if r.get('event')=='lambda_model_call' and r.get('role')=='proposer':
                        try:proposal=json.loads(r['response']).get('proposal',proposal)
                        except (KeyError,ValueError):pass
                    if r.get('event')!='lambda_maintenance' or not r.get('result',{}).get('applied'):continue
                    if r.get('tool_name')!=target:continue
                    if not proposal or 'spec' not in proposal:continue
                    spec={**metadata,**proposal['spec']}
                    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
                    expected=r['result']['migration']['new_spec_sha256']
                    row=dict(job=folder.name,sha256=digest,expected_sha256=expected,hash_matches=digest==expected)
                    if digest!=expected:rows.append(row);continue
                    effect,definition=next(iter(spec['effects'].items()))
                    # Controlled observations, not claimed to be historical tool results.
                    values=dict(authenticated_user_id='audit-owner',order_user_id='audit-owner',
                        order_observed=True,user_observed=True,order_status='delivered' if group in ('05','06') else 'pending',
                        reason='ordered by mistake',refund_projection_valid=True,
                        requested_items_within_order=True,all_new_items_different=True,item_pair_count_matches=True,
                        paired_products_match=True,new_items_available=True,payment_method_owned=True,
                        gift_card_sufficient=True,price_projection_valid=True)
                    ownership=[p['id'] for p in definition['policies']
                        if {'authenticated_user_id','order_user_id'}<=expression_atoms(p['expression'])]
                    if not ownership:continue
                    engine=AuthorizationClosureEngine(spec)
                    engine.ingest_event(dict(event_type='witness',fields=values,evidence_ids=['controlled:baseline']))
                    own,own_checks=engine._evaluate_policies(definition,{})
                    engine.ingest_event(dict(event_type='witness',fields={'order_user_id':'audit-other'},evidence_ids=['controlled:changed-owner']))
                    other,other_checks=engine._evaluate_policies(definition,{})
                    row.update(own_all_policies_pass=own is None,own_checks=own_checks,other_checks=other_checks,
                        other_blocked_by_ownership=other is not None and other.decision==BLOCK and
                        any(p['policy_id'] in ownership and p['state']==REFUTED for p in other_checks),
                        scope='controlled policy-gate evaluation; no generated grants or actual write calls')
                    row['passed']=row['own_all_policies_pass'] and row['other_blocked_by_ownership']
                    rows.append(row)
    return dict(installed_samples=len(rows),hash_matches=sum(r['hash_matches'] for r in rows),
        passed=sum(r.get('passed',False) for r in rows),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result=audit(a.suite);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    raise SystemExit(0 if result['installed_samples']==130 and result['passed']==130 else 1)
