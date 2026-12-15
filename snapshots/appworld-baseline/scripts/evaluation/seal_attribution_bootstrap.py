"""Record a zero-case bootstrap recovery and bind exact restored prompt bytes."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    old=load(BASE/'online_plan.json'); cpu=load(BASE/'bootstrap_failure/cpu_ready.json')
    assert cpu['passed'] and not cpu['skipped']
    attempt=BASE/'online/airline/raw/attempt0'
    m=load(attempt/'attempt_manifest.json')
    assert m['results_sha256'] is None and m['accepted']==[]
    assert not (BASE/'online.lock').exists()
    assert not list((BASE/'online').rglob('results.json'))
    assert 'FileNotFoundError' in (attempt/'run.log').read_text(encoding='utf-8')
    restored=load(BASE/'bootstrap_failure/restoration.json')
    assert sha(ROOT/restored['target'])==restored['sha256']
    plan=copy.deepcopy(old)
    for f,h in old['runtime_code'].items():
        actual=sha(ROOT/f)
        if actual!=h:
            backup=BASE/'bootstrap_failure/prior_code'/f.replace('/','__')
            assert backup.exists() and sha(backup)==h, 'unrecorded compatibility change: '+f
            plan['runtime_code'][f]=actual
    for path in [ROOT/restored['target'],ROOT/'scripts/evaluation/restore_tau_aux_data.py',
                 Path(__file__),ROOT/'tests/test_attribution_bootstrap.py',BASE/'bootstrap_failure/cpu_ready.json']:
        plan['runtime_code'][path.relative_to(ROOT).as_posix()]=sha(path)
    plan['bootstrap_skips']={'online/airline/raw/attempt0':{
        'attempt_manifest_sha256':sha(attempt/'attempt_manifest.json'), 'run_log_sha256':sha(attempt/'run.log'),
        'reason':'missing archived user guidelines; failed in prepare_batch/get_info before case execution'}}
    plan['bootstrap_recovery']={'prior_plan_sha256':sha(BASE/'online_plan.json'),
        'restoration_sha256':sha(BASE/'bootstrap_failure/restoration.json'),
        'cpu_tests':cpu['test_count'],'model_prompt_content_changed':False,'method_settings_changed':False,
        'case_results_transferred':False}
    with (BASE/'online_plan.runtime_ready.json').open('x',encoding='utf-8') as f:
        f.write(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'ready':True,'tests':cpu['test_count'],'planned_cases':32,'skipped_bootstrap_attempts':1}))

if __name__=='__main__':main()
