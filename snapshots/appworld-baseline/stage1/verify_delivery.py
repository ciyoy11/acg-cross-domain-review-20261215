"""Validate deliverable completeness without changing runtime or calling models."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/pilot_v2'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
summary=read(RUN/'summary_stage1.json')
assert summary['status']=='complete'
checked=[]
for mode in ['bootstrap_A','raw','vanilla_fva','orig_acg']:
    paths=sorted((RUN/mode).glob('*/job_meta.json'))
    assert len(paths)==20,(mode,len(paths))
    for path in paths:
        assert read(path)['status']=='completed',str(path)
        for name in ['trajectory.json','acg_audit.jsonl','eval_result.json','api_usage.jsonl','job_meta.json']:
            assert (path.parent/name).is_file(),str(path.parent/name)
        if mode!='bootstrap_A':
            rep=read(RUN/'replay_audit_v2'/mode/(path.parent.name+'.json'))
            assert rep['verified'],(mode,path.parent.name)
        checked.append(str(path.parent.relative_to(ROOT)))
frozen=read(RUN/'frozen_manifest.json')
names=['vendor/acg/core.py','guard.py','test_guard.py','run_stage1.py','model_client.py',
       'confirmation.py','evaluate_official.py','models.json','pilot_20_tasks.json',
       'task_splits.json','appworld_tool_manifest.json','requirements.freeze.txt','PROTOCOL_STATUS.md']
for name in names:
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==frozen['file_sha256'][name],name
failure=read(RUN/'failure_audit_20.json')
assert all(x['primary_cause']!='UNRESOLVED' and x['observed_replay_verified'] for x in failure['failures'])
assert len(read(RUN/'safety_audit.json')['jobs'])==60
assert all(summary['arms'][m]['usage_missing_calls']==0 for m in summary['arms'])
assert all(summary['arms'][m]['guarded_successful_writes_without_matching_allowed_commit']==0 for m in ['vanilla_fva','orig_acg'])
result=dict(completed=True,bootstrap_trajectories=20,evaluated_trajectories=60,
    replay_matches=60,frozen_runtime_files_unchanged=len(names),all_acg_failures_annotated=len(failure['failures']),
    historical_75_58_mapping='unavailable; left null, never fabricated',
    historical_reproduction=False,safety='post-hoc intervals; ambiguous scope and GET-side-effect limitation explicitly retained',
    jobs=checked)
(ROOT/'DELIVERY_STATUS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='jobs'},ensure_ascii=False,indent=2))
