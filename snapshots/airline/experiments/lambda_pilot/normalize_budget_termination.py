"""Postprocess proven reasoning-only budget stops, without new inference."""
import json

def normalize(suite, name):
    output=suite/name
    target=output/'manifest.budget_terminated.json'
    if target.exists():return target
    errors_path=output/'infrastructure_errors.json'
    if not errors_path.exists():return None
    errors=json.loads(errors_path.read_text())
    if not errors or not all((e.get('info') or {}).get('error','').startswith(
        'AssistantMessage must have either content or tool_calls') for e in errors):return None
    models=json.loads((suite/'models.json').read_text())
    caps={models[role]['max_tokens'] for role in ('agent_model','user_model')}
    ledger=output/'transport_calls.jsonl'
    if not ledger.exists():return None
    evidence=[]
    for index,line in enumerate(ledger.read_text().splitlines()):
        row=json.loads(line);usage=row.get('usage') or {}
        if usage.get('completion_tokens') in caps and usage.get('completion_tokens',0)>0 and (
            usage.get('completion_tokens_details') or {}).get('reasoning_tokens')==usage['completion_tokens']:
            evidence.append(dict(ledger_line=index+1,usage=usage))
    # Require an unambiguous condition-level correspondence. Other exceptions
    # and ambiguous evidence remain stopped for investigation.
    if len(evidence)!=len(errors):return None
    data=json.loads((suite/'data.json').read_text())
    results_path=__import__('pathlib').Path(data['data_root'])/'simulations'/(suite.name+'_'+name)/'results.json'
    raw=json.loads(results_path.read_text())
    simulations={str(s['task_id']):s for s in raw['simulations']}
    ids=json.loads((suite/'suite.json').read_text())['task_ids']
    failed={str(e['task_id']) for e in errors}
    if set(simulations)!=set(ids):return None
    raw_rewards=[];rewards=[]
    for task in ids:
        simulation=simulations[task];reward=(simulation.get('reward_info') or {}).get('reward')
        if task not in failed and reward is None:return None
        if task in failed and simulation['termination_reason']!='infrastructure_error':return None
        raw_rewards.append(reward);rewards.append(0.0 if task in failed else reward)
    manifest=dict(schema='recorded-budget-termination-v1',task_ids=ids,raw_rewards=raw_rewards,rewards=rewards,
        mean_reward=sum(rewards)/len(rewards),model_output_budget_failed_tasks=sorted(failed),
        original_results_path=str(results_path),evidence=evidence,
        interpretation='Unfinished episodes count as failures under the existing output budget. Null official rewards remain in raw_rewards; no official evaluation is fabricated. No task rerun, output increase or raw-record edit.')
    target.write_text(json.dumps(manifest,indent=2))
    return target
