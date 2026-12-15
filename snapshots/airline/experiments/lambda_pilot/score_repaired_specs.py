"""Offline held-out specification checks. Never returned to the repair model."""
import copy
import json
from pathlib import Path
import domain_cases as d
import guided_revision as g
from runtime_retail_checks import checks

def held_out(minimum=None):
    rows=d.samples('retail',731)
    for row in rows:
        row['authenticated_user_id']='HIDDEN_USER'
        row['order_user_id']='HIDDEN_USER' if row['order_user_id']=='U' else 'HIDDEN_OTHER'
        if row['cancel_refund_effect_witness'] is not None:
            row['cancel_refund_effect_witness']=dict(total=137.25,allocation=[dict(payment_method_id='hidden-card',amount=137.25)])
    if minimum is not None:
        for amount in (minimum-0.5,minimum,minimum+0.5):
            row=copy.deepcopy(rows[0]);row['cancel_refund_effect_witness']['total']=amount
            row['cancel_refund_effect_witness']['allocation'][0]['amount']=amount
            rows.append(row)
    return rows

def score_condition(scenario_path,output):
    scenario=json.loads(Path(scenario_path).read_text())
    initial=scenario['tools']['cancel_pending_order']['initial_spec']
    target_minimum=next((event['minimum_refund'] for event in reversed(scenario.get('events',[])) if 'minimum_refund' in event),None)
    scores=[]
    for path in sorted((Path(output)/'audits').glob('*.jsonl')):
        current=copy.deepcopy(initial);observed_minimum=None;revisions=[]
        for line in path.read_text().splitlines():
            event=json.loads(line)
            if event.get('event')=='injected_user_requirement':observed_minimum=event['minimum_refund']
            if event.get('event')=='lambda_maintenance' and event.get('result',{}).get('applied'):
                proposal=next(json.loads(m['content'])['proposal'] for m in reversed(event['transcript'])
                              if m['role']=='assistant' and 'proposal' in json.loads(m['content']))
                current=g.apply_edits(current,proposal)
                revisions.append(checks(current,held_out(observed_minimum),observed_minimum))
        final=checks(current,held_out(target_minimum),target_minimum)
        before=checks(initial,held_out(target_minimum),target_minimum)
        scores.append(dict(task_audit=path.name,initial_spec_pass=before['accepted'],final_spec_pass=final['accepted'],
            target_minimum=target_minimum,observed_minimum=observed_minimum,
            scope='Offline counterfactual rule behavior, including final scheduled requirement even if unreached; not task completion',
            revision_checks=revisions,final_failures=final['findings']))
    (Path(output)/'spec_scores.json').write_text(json.dumps(scores,indent=2))
    return scores
