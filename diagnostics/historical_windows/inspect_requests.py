"""Reconstruct requests through installed runtime without API calls; optional bounded live probe."""
import argparse
import copy
import getpass
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('D:/iclr/ACG-airline-repair-v5-20261215')
OUT = Path(__file__).resolve().parent
os.environ['ACG_AIRLINE_DATA_ROOT']='D:/iclr/Authorization-Closure-Graphs-review/repos/public-download/tau2-bench-main/data'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/lambda_pilot')]
spec = importlib.util.spec_from_file_location('airline_runner', ROOT / 'scripts/run_tau_airline.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
from tau2.domains.airline.environment import get_environment, get_tasks
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.runner.build import build_user
from tau2.utils import llm_utils
from acg.integrations.lambda_model_config import configure_lambda_model
from acg.integrations.tau_airline import TauAirlineACGAgent
from unified_retail import create_maintenance

class Captured(BaseException):
    def __init__(self, request): self.request = copy.deepcopy(request)

def capture(**kwargs):
    raise Captured(kwargs)

def get_request(fn):
    try: fn()
    except Captured as caught: return caught.request
    raise RuntimeError('No request captured')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true', help='Exactly three requests, no automatic retries or task execution')
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'runs/paper_airline_v5/models_used.json').read_text())
    original_key=os.environ.get('MODEL_API_KEY')
    os.environ['MODEL_API_KEY']=original_key or 'OFFLINE_CAPTURE_NO_NETWORK'
    configure_lambda_model(cfg['lambda_model'])
    if original_key is None: os.environ.pop('MODEL_API_KEY',None)
    env = get_environment()
    tasks = {str(t.id): t for t in get_tasks()}
    llm_utils.completion = capture
    llm_utils.to_litellm_messages = runner.to_litellm_messages_preserving_provider_metadata
    agent = TauAirlineACGAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
        llm=cfg['agent_model']['requested'], llm_args=runner.llm_args(cfg['agent_model'],cfg['runtime']),
        db_path=runner.DATA_DIR / 'tau2/domains/airline/db.json', audit_path=None,
        maintenance_factory=create_maintenance)
    manifest = next((ROOT / 'runs/paper_airline_v5/acg/18').glob('*/output/manifest.json'))
    sim = json.loads(Path(json.loads(manifest.read_text())['results_path']).read_text())['simulations'][0]
    history=[]
    main_request=None
    for row in sim['messages']:
        if row['role'] not in ('user','assistant'): continue
        cls = UserMessage if row['role']=='user' else AssistantMessage
        msg = cls(role=row['role'],content=row['content'])
        if row['role']=='user' and 'omar_davis_3817' in (row['content'] or ''):
            state=agent.get_init_state(message_history=history)
            main_request=get_request(lambda: agent.generate_next_message(msg,state))
            break
        history.append(msg)
    assert main_request is not None
    user=build_user('user_simulator',env,tasks['21'],llm=cfg['user_model']['requested'],
        llm_args=runner.llm_args(cfg['user_model'],cfg['runtime']))
    # Official initial assistant greeting is taken from the saved task-18 trajectory.
    greeting=next(r['content'] for r in sim['messages'] if r['role']=='assistant')
    user_request=get_request(lambda:user.generate_next_message(AssistantMessage(role='assistant',content=greeting),user.get_init_state()))
    requests={'agent_after_user_id': main_request, 'simulator_first_message': user_request}
    runner.transport.MODEL_ROUTES={cfg['agent_model']['wire_model']:{'wire_model':cfg['agent_model']['wire_model'],'base_url':cfg['agent_model']['endpoint'],'key_env':'MODEL_API_KEY'}}
    payloads={}
    for name, request in requests.items():
        request=copy.deepcopy(request)
        model=request.pop('model'); messages=request.pop('messages'); tools=request.pop('tools',None); choice=request.pop('tool_choice',None)
        payloads[name]=runner.transport.make_payload(model,messages,tools,choice,request)
    # Store only reconstructed public messages/schema. Credentials and reasoning are excluded.
    (OUT/'reconstructed_requests.json').write_text(json.dumps(payloads,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'source':'reconstructed with installed v5 runtime, not a captured historical HTTP request', 'api_calls':0,
        'agent':{'last_messages':main_request['messages'][-4:], 'tools':[t['function']['name'] for t in main_request['tools']],
                 'roles':[m['role'] for m in main_request['messages']], 'user_id_present': 'omar_davis_3817' in json.dumps(main_request['messages'])},
        'simulator':{'roles':[m['role'] for m in user_request['messages']], 'tools':bool(user_request.get('tools')),
            'scenario_present':str(tasks['21'].user_scenario) in user_request['messages'][0]['content']},
        'greeting':greeting}
    (OUT/'offline_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(OUT/'offline_report.json'),'api_calls':0,'user_id_present':report['agent']['user_id_present'],'scenario_present':report['simulator']['scenario_present']}),flush=True)
    if not args.live: return
    os.environ['MODEL_API_KEY']=os.environ.get('MODEL_API_KEY') or getpass.getpass('Tongji API Key (hidden input): ').strip()
    if not os.environ['MODEL_API_KEY']: raise ValueError('Empty API key')
    # Original budgets and model retained. A short control distinguishes basic service availability.
    control=copy.deepcopy(main_request)
    control.update(messages=[{'role':'system','content':'Return exactly OK.'},{'role':'user','content':'Connection check.'}],tools=None,tool_choice=None,max_tokens=128)
    runs=[]
    target=OUT/('live_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
    for name,request in [('short_control',control),*requests.items()]:
        print('Probing '+name,flush=True)
        request=copy.deepcopy(request); request['num_retries']=0
        started=time.perf_counter()
        try:
            response=runner.transport.direct_completion(**request)
            data=response.model_dump() if hasattr(response,'model_dump') else response
            choice=(data.get('choices') or [{}])[0]; message=choice.get('message') or {}
            row={'name':name,'model':data.get('model'),'finish_reason':choice.get('finish_reason'),'usage':data.get('usage'),
                 'content':message.get('content'),'tool_calls':message.get('tool_calls')}
        except Exception as error:
            row={'name':name,'error_type':type(error).__name__}
        row['seconds']=round(time.perf_counter()-started,3); runs.append(row)
        target.write_text(json.dumps(runs,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'name':name,'finish_reason':row.get('finish_reason'),'has_text':bool(row.get('content')),'tool_calls':len(row.get('tool_calls') or []),'seconds':row['seconds'],'report':str(target)}),flush=True)

if __name__=='__main__': main()
