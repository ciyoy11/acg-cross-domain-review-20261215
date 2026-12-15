"""Gate result reuse on old self-reproduction plus new frozen-trace equivalence."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    old=json.loads(args.old.read_text(encoding='utf-8'));new=json.loads(args.new.read_text(encoding='utf-8'))
    assert old['source_results_sha256']==new['source_results_sha256']
    assert old['db_sha256']==new['db_sha256']
    assert not old['different_task_ids'],'old adapter did not reproduce its own source trajectories'
    assert old['trace_runner_sha256']==new['trace_runner_sha256']
    before={r['task_id']:r for r in old['tasks']};after={r['task_id']:r for r in new['tasks']}
    assert set(before)==set(after)
    unchanged=[];changed=[];proof={}
    def projection(trace):
        return [(x['message_index'],x['visible_sha256'],x['model_generation_used'],x['model_history_sha256']) for x in trace]
    for task in sorted(before,key=int):
        a,b=before[task],after[task]
        equal=b['equivalent_to_recorded_visible_trace'] and projection(a['trace'])==projection(b['trace'])
        (unchanged if equal else changed).append(task)
        proof[task]={'equal_visible_outputs_and_model_histories':equal,'checked_turns':b['checked_assistant_turns'],
                     'first_difference_message':(b['first_difference'] or {}).get('message_index')}
    out={'schema':'acg-fixed-trajectory-version-equivalence-v1','passed':True,
         'source_results_sha256':old['source_results_sha256'],'unchanged_task_ids':unchanged,'replacement_task_ids':changed,
         'old_self_reproduction':True,'model_calls':0,'network_calls':0,'per_task':proof,
         'code_sha256':{'old':old['code_sha256'],'new':new['code_sha256']},
         'replay_sha256':{'old':sha(args.old),'new':sha(args.new)},
         'scope':'equivalence of these frozen trajectories and recorded model-choice inputs, not a claim about every possible future stochastic trajectory',
         'mechanism_audit_provenance':'unchanged online transcripts may be reused; new internal state traces are CPU replays, never relabeled as new online observations'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'unchanged':unchanged,'replacement':changed,'passed':True}))


if __name__=='__main__':main()
