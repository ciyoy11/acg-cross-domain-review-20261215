"""Bounded four-arm pilot: same official runner, first valid attempt, no scoring gate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/mechanism/attribution_20260910'
PLAN_NAME = 'online_plan.json'


def now(): return datetime.now(timezone.utc).isoformat()
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify():
    plan = load(BASE / PLAN_NAME); selected = load(BASE / 'selection.json')
    assert sha(BASE / 'selection.json') == plan['selection_sha256']
    assert sha(BASE / 'cpu_full.json') == plan['cpu_sha256']
    for f, h in plan['runtime_code'].items(): assert sha(ROOT / f) == h, f
    for f, h in selected['configs'].items(): assert sha(ROOT / f) == h, f
    for domain, expected in selected['official_data']['domains'].items():
        d = ROOT / selected['official_data']['data_root'] / 'tau2/domains' / domain
        for name, filename in [('db', 'db.json'), ('tasks', 'tasks.json'), ('policy', 'policy.md')]:
            assert sha(d / filename) == expected[name + '_sha256']
    return plan, selected


def health(config):
    m = config['agent_model']; key = os.environ[m['key_env']]
    rows = []
    for _ in range(2):
        body = {'model': m['wire_model'], 'messages': [{'role': 'user', 'content': 'Reply exactly OK.'}],
                'max_tokens': 16, 'temperature': 0, 'stream': False, **m.get('extra_body', {})}
        request = urllib.request.Request(m['endpoint'].rstrip('/') + '/chat/completions',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=240) as response: value = json.load(response)
        elapsed = time.monotonic() - start
        text = (value.get('choices') or [{}])[0].get('message', {}).get('content', '')
        assert value.get('model') == m['required_returned'] and text.strip() == 'OK' and elapsed <= 240
        rows.append({'passed': True, 'model': value['model'], 'seconds': elapsed,
                     'usage': value.get('usage'), 'content_length': len(text)})
    return rows


def valid(sim):
    return (sim.get('termination_reason') not in {'infrastructure_error', 'unexpected_error', 'timeout', None}
            and (sim.get('reward_info') or {}).get('reward') in {0, 1})


def run():
    plan, selection = verify()
    assert os.environ.get('DEEPSEEK_API_KEY'), 'memory-only DEEPSEEK_API_KEY required'
    secret = os.environ['DEEPSEEK_API_KEY']
    def clean(t): return str(t).replace(secret, '[REDACTED]')
    lock = BASE / 'online.lock'
    with lock.open('x', encoding='utf-8') as f: f.write(json.dumps({'pid': os.getpid(), 'started': now()}))
    state = {'state': 'starting', 'pid': os.getpid(), 'planned': 32, 'completed': 0,
             'started_at': now(), 'monitor_seconds': 600, 'jobs': [], 'issues': []}
    def status(**kw):
        state.update(kw, updated_at=now()); write(BASE / 'online_status.json', state)
    data_root = ROOT / selection['official_data']['data_root']
    try:
        for job in plan['jobs']:
            verify()
            key = job['domain'] + '/' + job['arm']; folder = BASE / 'online' / job['domain'] / job['arm']
            if (folder / 'selection_manifest.json').exists():
                raise RuntimeError('existing completed job requires explicit resume, not duplicate execution')
            config = load(ROOT / job['config']); selected = {}; sources = {}; template = None; definitions = {}
            for attempt in range(2):
                pending = [i for i in job['task_ids'] if i not in selected]
                if not pending: break
                adir = folder / f'attempt{attempt}'
                relative_attempt = adir.relative_to(BASE).as_posix()
                skipped = plan.get('bootstrap_skips', {}).get(relative_attempt)
                if adir.exists() and skipped:
                    assert sha(adir / 'attempt_manifest.json') == skipped['attempt_manifest_sha256']
                    assert sha(adir / 'run.log') == skipped['run_log_sha256']
                    assert not load(adir / 'attempt_manifest.json')['accepted'] and not (adir / 'results.json').exists()
                    continue
                adir.mkdir(parents=True, exist_ok=False)
                status(state='health_probe', current_job=key, attempt=attempt)
                write(adir / 'health.json', health(config))
                run_name = f"{plan.get('run_prefix', 'attribution_20260910')}_{job['domain']}_{job['arm']}_attempt{attempt}"
                extra = ['--return-contract', str(ROOT / plan['return_contract'])] if plan.get('return_contract') else []
                command = [sys.executable, '-u', str(ROOT / 'scripts/run_tau_attribution.py'),
                    '--domain', job['domain'], '--arm', job['arm'], *extra, '--', '--config', str(ROOT / job['config']),
                    '--output-dir', str(adir / 'runner'), '--run-name', run_name, '--task-ids', *pending]
                child = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
                write(adir / 'running.json', {'pid': child.pid, 'command': command, 'task_ids': pending,
                    'started_at': now(), 'run_name': run_name})
                status(state='running', child_pid=child.pid, task_ids=pending)
                with (adir / 'run.log').open('x', encoding='utf-8') as log:
                    for line in child.stdout: log.write(clean(line)); log.flush()
                code = child.wait(); raw = data_root / 'simulations' / run_name / 'results.json'
                accepted = []
                if raw.exists():
                    shutil.copy2(raw, adir / 'results.json'); data = load(raw); template = data
                    definitions.update({str(t['id']): t for t in data.get('tasks', [])})
                    # Retain every native attempt; first valid trajectory wins.
                    for sim in data.get('simulations', []):
                        i = str(sim['task_id'])
                        if i in pending and i not in selected and valid(sim):
                            selected[i] = sim; sources[i] = {'attempt': attempt, 'source_sha256': sha(raw)}; accepted.append(i)
                write(adir / 'attempt_manifest.json', {'exit_code': code, 'requested': pending,
                    'accepted': accepted, 'results_sha256': sha(raw) if raw.exists() else None,
                    'completed_at': now(), 'normal_zero_reward_retried': False})
                if code != 0:
                    # Do not bypass a runner model-identity failure by merging its raw output.
                    raise RuntimeError(f'runner failed for {key}; inspect archived attempt before resuming')
                status(state='attempt_complete', child_pid=None)
            missing = [i for i in job['task_ids'] if i not in selected]
            if missing: raise RuntimeError(f'first-valid completion missing for {key}: {missing}')
            result = dict(template, simulations=[selected[i] for i in job['task_ids']],
                          tasks=[definitions[i] for i in job['task_ids']], simulation_index=None)
            write(folder / 'results.json', result)
            write(folder / 'selection_manifest.json', {'arm': job['arm'], 'sources': sources,
                'plan_sha256': sha(BASE / PLAN_NAME), 'results_sha256': sha(folder / 'results.json'),
                'rule': 'chronologically first valid completion; zero rewards and max_steps retained'})
            summary = {'domain': job['domain'], 'arm': job['arm'], 'tasks': len(selected),
                       'successes': sum(s['reward_info']['reward'] == 1 for s in selected.values()),
                       'termination': dict(Counter(s['termination_reason'] for s in selected.values()))}
            state['jobs'].append(summary); status(state='job_complete', completed=state['completed'] + len(selected))
        status(state='complete', finished_at=now(), safety='not yet reviewed')
        return 0
    except Exception as exc:
        state['issues'].append({'type': type(exc).__name__, 'detail': clean(exc)})
        status(state='needs_attention', child_pid=None, finished_at=now())
        return 2
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--verify-only', action='store_true')
    p.add_argument('--plan-name', default='online_plan.json')
    p.add_argument('--study-dir', type=Path); a = p.parse_args()
    if a.study_dir:
        supplied = a.study_dir.resolve()
        if not supplied.is_relative_to(BASE.resolve()):
            raise ValueError('study directory must remain inside the attribution study')
        BASE = supplied
    if Path(a.plan_name).name != a.plan_name or not a.plan_name.endswith('.json'):
        raise ValueError('plan name must be a local JSON filename')
    PLAN_NAME = a.plan_name
    if a.verify_only:
        verify(); print('frozen inputs verified; no API call')
    else:
        raise SystemExit(run())
