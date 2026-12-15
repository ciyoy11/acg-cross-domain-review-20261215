"""Replay the captured real first request; test a larger budget only on empty length termination."""
import copy
import getpass
import json
import os
from pathlib import Path
import time
import inspect_requests as setup

root=Path(__file__).resolve().parent
request=json.loads((root/'actual_runtime_request.json').read_text(encoding='utf-8'))
setup.runner.transport.MODEL_ROUTES={'DeepSeek-V4.1-Flash':{'base_url':request['api_base'],'wire_model':'DeepSeek-V4.1-Flash','key_env':'MODEL_API_KEY'}}
os.environ['MODEL_API_KEY']=getpass.getpass('Tongji API Key (hidden input): ').strip()
if not os.environ['MODEL_API_KEY']: raise SystemExit('Empty API key')
report=root/('exact_runtime_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
rows=[]
try:
    for budget in (4096,8192):
        current=copy.deepcopy(request)
        current['max_tokens']=budget
        current['num_retries']=0
        print(f'Actual task-18 simulator request; max_tokens={budget}; seed={current.get("seed")}',flush=True)
        start=time.perf_counter()
        try:
            response=setup.runner.transport.direct_completion(**current).model_dump()
            choice=(response.get('choices') or [{}])[0]
            message=choice.get('message') or {}
            row={'budget':budget,'seed':current.get('seed'),'model':response.get('model'),
                 'finish_reason':choice.get('finish_reason'),'usage':response.get('usage'),
                 'content':message.get('content'),'tool_calls':message.get('tool_calls')}
        except Exception as error:
            row={'budget':budget,'error_type':type(error).__name__}
        row['seconds']=round(time.perf_counter()-start,3)
        rows.append(row)
        report.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'report':str(report),'budget':budget,'finish_reason':row.get('finish_reason'),
                          'has_text':bool(row.get('content')),'usage':row.get('usage'),'error_type':row.get('error_type')}),flush=True)
        if row.get('content') or row.get('tool_calls') or row.get('finish_reason')!='length': break
finally:
    os.environ.pop('MODEL_API_KEY',None)
