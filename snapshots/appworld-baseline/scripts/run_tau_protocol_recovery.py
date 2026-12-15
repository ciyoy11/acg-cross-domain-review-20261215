"""Treat empty protocol replies as request errors; never change valid outputs.

The existing direct transport's request_retries budget handles the exception.
Explicit refusal text is presented, not retried or converted into an approval.
No reasoning content is exposed, and no prompt/decoding setting is modified.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]

class EmptyProviderMessage(RuntimeError):pass

def normalize_wire(raw):
    choices=raw.get('choices') or []
    if not choices:raise EmptyProviderMessage('provider returned no choices')
    message=choices[0].get('message') or {}
    if message.get('content') or message.get('tool_calls'):
        return raw,'unchanged'
    refusal=message.get('refusal')
    if isinstance(refusal,str) and refusal.strip():
        result=copy.deepcopy(raw);result['choices'][0]['message']['content']=refusal
        return result,'explicit_refusal_preserved'
    raise EmptyProviderMessage('provider returned neither text nor tool calls nor explicit refusal')

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--domain',choices=['airline','retail'],required=True)
    p.add_argument('runner_arguments',nargs=argparse.REMAINDER);a=p.parse_args()
    if a.capture.exists():raise FileExistsError(a.capture)
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
    from acg import transport
    from diagnose_tau_empty_response import structural_summary
    original_response=transport.ModelResponse;original_completion=transport.direct_completion
    context=threading.local();lock=threading.Lock()
    def record(row):
        row.update(getattr(context,'request',{}))
        with lock:
            a.capture.parent.mkdir(parents=True,exist_ok=True)
            with a.capture.open('a',encoding='utf-8') as out:
                out.write(json.dumps(row,sort_keys=True)+'\n')
    def response(**raw):
        parsed=original_response(**raw)
        try:normalized,event=normalize_wire(raw)
        except EmptyProviderMessage:
            record({'event':'empty_protocol_request_retry',**structural_summary(raw,parsed)})
            raise
        if event=='unchanged':return parsed
        record({'event':event,**structural_summary(raw,parsed)})
        return original_response(**normalized)
    def completion(**kwargs):
        context.request={'requested_model':kwargs.get('model'),
            'history_sha256':hashlib.sha256(json.dumps(kwargs.get('messages') or [],sort_keys=True).encode()).hexdigest(),
            'request_retries':kwargs.get('num_retries',2)}
        return original_completion(**kwargs)
    transport.ModelResponse=response;transport.direct_completion=completion
    rest=a.runner_arguments[1:] if a.runner_arguments[:1]==['--'] else a.runner_arguments
    sys.argv=[str(ROOT/f'scripts/run_tau_{a.domain}.py'),*rest]
    runpy.run_path(sys.argv[0],run_name='__main__')

if __name__=='__main__':main()
