"""Replay identical recorded choices through attribution arms; stop at divergence."""
import copy
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'repos/tau2-bench-runner/src'),str(ROOT/'scripts/evaluation')]
os.environ['TAU2_DATA_DIR']=str(ROOT/'repos/tau2-bench-verified/data')
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['CUSTOM_TIKTOKEN_CACHE_DIR']=str(ROOT/'tmp/tau_tokenizer_cache')
os.environ['LOGURU_LEVEL']='ERROR'
from replay_recorded_choices import replay, sha
from acg.attribution import TransactionLocalAdapter
from acg.integrations.tau_airline import TauAirlineACGAgent
from acg.integrations.tau_retail import TauRetailACGAgent

def blocked(*a,**kw):raise RuntimeError('CPU exposure audit prohibits network')

def replay_as(sim, domain, arm, comparator=None):
    cls=TauAirlineACGAgent if domain=='airline' else TauRetailACGAgent
    db=ROOT/'repos/tau2-bench-verified/data/tau2/domains'/domain/'db.json'
    if arm=='full':return replay(sim,domain,db,comparator=comparator)
    def new_adapter(agent):
        return TransactionLocalAdapter(study_arm=arm,tool_manifest=agent.tool_manifest.manifest,
            recovery_manifest=agent.recovery_manifest,effect_spec_loader=agent._load_spec,
            state_cache=agent.state_cache,witness_fields=agent.global_witness_fields,
            witness_evidence=tuple(agent.witness_evidence),witness_projector=agent._project_session_candidate)
    with patch.object(cls,'_new_adapter',new_adapter):
        return replay(sim,domain,db,comparator=comparator)

def main():
    socket.socket.connect=blocked;socket.create_connection=blocked
    rows=[]
    for domain in ['airline','retail']:
        for source_arm in ['single_step','single_step_repair','full']:
            path=BASE/'online'/domain/source_arm/'results.json'
            data=json.loads(path.read_text(encoding='utf-8'))
            for sim in data['simulations']:
                reference=replay_as(sim,domain,source_arm)
                row={'domain':domain,'source_arm':source_arm,'task_id':str(sim['task_id']),
                     'source_sha256':sha(path),'reference':reference,'counterfactuals':{}}
                if reference['visible_equivalent']:
                    for target in ['single_step','single_step_repair','full']:
                        if target!=source_arm:
                            row['counterfactuals'][target]=replay_as(sim,domain,target,reference)
                rows.append(row)
    output={'schema':'attribution-fixed-choice-exposure-v1','model_calls':0,
        'reference_traces':len(rows),'reference_matches':sum(r['reference']['visible_equivalent'] for r in rows),
        'counterfactual_comparisons':sum(len(r['counterfactuals']) for r in rows),
        'visible_differences':sum(not v['visible_equivalent'] for r in rows for v in r['counterfactuals'].values()),
        'rows':rows,'scope':'Conditional on each recorded choice stream; never substitutes for fresh online outcomes.'}
    with (BASE/'exposure_audit.json').open('x',encoding='utf-8') as f:
        f.write(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='rows'}))

if __name__=='__main__':main()
