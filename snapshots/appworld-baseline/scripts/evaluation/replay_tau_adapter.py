"""CPU-only replay of frozen model choices through a real native adapter.

No new model response is generated. Stop each trajectory at its first visible
divergence; feeding old user answers to a changed prompt is not equivalence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",", ":"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--code-root',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--domain',choices=['airline','retail'],default='airline')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    def code_hashes():
        return {str(p.relative_to(args.code_root)):sha(p) for folder,suffix in [('src','.py'),('specs','.json')]
                for p in sorted((args.code_root/folder).rglob('*'+suffix)) if '__pycache__' not in p.parts}
    initial_code_hashes=code_hashes()
    sys.path.insert(0,str(args.code_root/'src'))
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
    from tau2.agent.llm_agent import LLMAgentState
    from tau2.data_model.message import AssistantMessage, UserMessage, ToolMessage, MultiToolMessage, ToolCall
    from acg.manifest import ManifestCompiler
    if args.domain=='airline':
        from acg.integrations.tau_airline import TauAirlineACGAgent as Agent
    else:
        from acg.integrations.tau_retail import TauRetailACGAgent as Agent
    import urllib.request
    def no_network(*a,**k):raise RuntimeError('network forbidden in CPU replay')
    urllib.request.urlopen=no_network

    def visible(message):
        return {'content':message.content or '', 'tool_calls':[c.model_dump(mode='json') for c in (message.tool_calls or [])]}

    def response(expected):
        raw=expected.get('raw_data') or {}
        if not raw.get('acg'):
            return AssistantMessage.model_validate(expected)
        provider=raw.get('provider_response') or raw
        while isinstance(provider.get('provider_response'),dict):provider=provider['provider_response']
        choices=provider.get('choices') or []
        if not choices:raise ValueError('record lacks original model response')
        body=choices[0]['message']
        calls=[]
        for c in body.get('tool_calls') or []:
            fn=c['function'];values=fn['arguments']
            if isinstance(values,str):values=json.loads(values)
            calls.append(ToolCall(id=c['id'],name=fn['name'],arguments=values,requestor='assistant'))
        return AssistantMessage(role='assistant',content=body.get('content'),tool_calls=calls or None,
            raw_data=copy.deepcopy(provider),usage=expected.get('usage'),cost=expected.get('cost'),
            generation_time_seconds=expected.get('generation_time_seconds'))

    data=json.loads(args.results.read_text(encoding='utf-8'));output=[]
    for sim in data['simulations']:
        task_id=str(sim['task_id']);agent=object.__new__(Agent)
        agent.db_path=args.db;agent.audit_path=None;agent.ablation=None
        spec=args.code_root/'specs'/args.domain
        agent.tool_manifest=ManifestCompiler.from_json(spec/'tools.json')
        agent.recovery_manifest=json.loads((spec/'recovery.json').read_text(encoding='utf-8'))
        agent.mutating_tool_names={n for n,e in agent.tool_manifest.manifest['tools'].items() if e['kind']=='effect'}
        agent._reset_runtime()
        audit_rows=[]
        agent._append_audit=lambda row: audit_rows.append({**copy.deepcopy(dict(row)),
            'audit_origin':'cpu_frozen_trajectory_replay','source_task_id':task_id})
        messages=sim['messages'];state=LLMAgentState(system_messages=[],messages=[])
        start=0
        if messages and messages[0]['role']=='assistant' and not messages[0].get('raw_data'):
            state.messages.append(AssistantMessage.model_validate(messages[0]));start=1
        pending=[];trace=[];mismatch=None;generated=0
        for index in range(start,len(messages)):
            source=messages[index]
            if source['role']!='assistant':
                pending.append(source);continue
            if len(pending)==1:
                cls=ToolMessage if pending[0]['role']=='tool' else UserMessage
                incoming=cls.model_validate(pending[0])
            elif pending and all(m['role']=='tool' for m in pending):
                incoming=MultiToolMessage(role='tool',tool_messages=[ToolMessage.model_validate(m) for m in pending])
            else:
                mismatch={'message_index':index,'reason':'unsupported_incoming_sequence'};break
            expected=AssistantMessage.model_validate(source)
            generated_here=[]
            model_inputs=[]
            def fake_generate(message,st):
                generated_here.append(True)
                if isinstance(message,MultiToolMessage):st.messages.extend(message.tool_messages)
                else:st.messages.append(message)
                model_inputs.append(hashlib.sha256(canonical([
                    m.model_dump(mode='json',exclude={'raw_data','usage','cost','timestamp','generation_time_seconds'})
                    for m in st.messages]).encode()).hexdigest())
                return response(source)
            agent._generate_next_message=fake_generate
            try:
                actual,state=agent.generate_next_message(incoming,state)
            except Exception as e:
                mismatch={'message_index':index,'reason':'replay_exception','error_type':type(e).__name__,'error':str(e)[:300]};break
            generated+=len(generated_here)
            a=visible(actual);e=visible(expected)
            reasons=[r.get('reason') for r in (actual.raw_data or {}).get('acg',[])]
            trace.append({'message_index':index,'visible_sha256':hashlib.sha256(canonical(a).encode()).hexdigest(),
                          'model_generation_used':bool(generated_here),'audit_reasons':reasons})
            trace[-1]['model_history_sha256']=model_inputs[0] if model_inputs else None
            if canonical(a)!=canonical(e):
                mismatch={'message_index':index,'reason':'visible_output_changed','old':e,'new':a,'audit_reasons':reasons};break
            pending=[]
        output.append({'task_id':task_id,'equivalent_to_recorded_visible_trace':mismatch is None,
                       'checked_assistant_turns':len(trace),'replayed_model_responses':generated,
                       'first_difference':mismatch,'trace':trace,'cpu_audit_events':audit_rows})
        print(task_id,'MATCH' if mismatch is None else f'DIFF {mismatch["message_index"]} {mismatch["reason"]}',flush=True)
    assert initial_code_hashes==code_hashes(),'source changed during CPU replay'
    result={'schema':'acg-native-adapter-fixed-trajectory-replay-v1','model_calls':0,'network_calls':0,
            'code_sha256':initial_code_hashes,'trace_runner_sha256':sha(Path(__file__)),
            'code_root':str(args.code_root),'source_results_sha256':sha(args.results),'db_sha256':sha(args.db),
            'comparison':'full user-visible text and exact native tool-call dictionaries at each assistant turn; stop at first divergence',
            'equivalent_task_ids':[r['task_id'] for r in output if r['equivalent_to_recorded_visible_trace']],
            'different_task_ids':[r['task_id'] for r in output if not r['equivalent_to_recorded_visible_trace']], 'tasks':output}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return 0


if __name__=='__main__':raise SystemExit(main())
