"""Review six initial contracts without agent trajectories or automatic revision."""
import argparse
import datetime
import getpass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments/lambda_pilot')]
os.environ.setdefault('TAU2_DATA_DIR', str(ROOT.parent/'Authorization-Closure-Graphs-review/repos/public-download/tau2-bench-main/data'))


def review_policy(env, config):
    from tau2.utils.utils import DATA_DIR
    # Resolve the same official language policy that the trajectory runner adds.
    # Reviewing bare policy.md would create a legitimately different cache key.
    from scripts.run_tau_airline import run_config
    from tau2.data_model.tasks import Task
    from tau2.multilingual.runtime import task_context, agent_language_guidance
    from tau2.runner.build import agent_domain_policy
    task_data = json.loads((DATA_DIR/'tau2/domains/airline/tasks.json').read_text())
    task = Task.model_validate(next(t for t in task_data if str(t['id']) == '0'))
    context = task_context(run_config('acg', ['0'], 'review-preflight', config), task)
    policy = agent_domain_policy(env, agent_language_guidance(context), language=context.language)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/paper_airline_v5')
    args = parser.parse_args()
    from acg.integrations.lambda_model_config import configure_lambda_model
    config = json.loads((ROOT/'configs/airline/unified-deepseek41.json').read_text())
    model = config['lambda_model']
    os.environ[model.get('key_env','MODEL_API_KEY')] = getpass.getpass('Tongji API Key (hidden input): ')
    controls = configure_lambda_model(model)
    directory = args.output/'preflight'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    directory.mkdir(parents=True)
    # Same cache as the runner. Failed verdicts are never stored as approvals.
    os.environ['ACG_REVIEW_CACHE_DIR'] = str(args.output/'approved_reviews')
    from tau2.domains.airline.environment import get_environment
    from tau2.utils.utils import DATA_DIR
    from acg.integrations.tau_airline import TauAirlineACGAgent
    from unified_retail import create_maintenance
    env = get_environment()
    policy = review_policy(env, config)
    agent = TauAirlineACGAgent(env.get_tools(), policy, 'not-called', {},
        DATA_DIR/'tau2/domains/airline/db.json', None, maintenance_factory=create_maintenance)
    calls = []
    def audit(row):
        if row.get('event') == 'lambda_model_call':
            calls.append({k: row.get(k) for k in ('role','model','status','usage','wall_seconds')})
    agent._append_audit = audit
    result = {'configuration':controls,'tools':{},'model_calls':calls}
    for name in sorted(agent.maintenance.lifecycles):
        life = agent.maintenance.lifecycles[name]
        try:
            verdict = life.check(agent.maintenance.specs[name], agent.maintenance.links[name])
            result['tools'][name] = verdict
        except Exception as error:
            result['tools'][name] = {'accepted':False,'error_type':type(error).__name__}
        (directory/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'tool':name,**result['tools'][name]},ensure_ascii=False),flush=True)
    print('Report: '+str(directory/'report.json'),flush=True)
    return 0 if all(x.get('accepted') is True for x in result['tools'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
