"""CPU-only integrity and descriptive paired summary for a completed pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/evaluation'),str(ROOT/'scripts'),str(ROOT/'src')]
from analyze_natural_mechanisms_overhead import summarize_full_results
from acg.attribution import GENERIC_REJECTION

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def summarize(base):
    status=load(base/'online_status.json')
    assert status['state']=='complete' and status['completed']==status['planned']==32
    plan=load(base/'online_plan.runtime_ready.json')
    cells=[]; by={}; checked_provider_messages=0
    for job in plan['jobs']:
        folder=base/'online'/job['domain']/job['arm']; path=folder/'results.json'
        manifest=load(folder/'selection_manifest.json')
        assert sha(path)==manifest['results_sha256']
        assert manifest['plan_sha256']==sha(base/'online_plan.runtime_ready.json')
        data=load(path); rows,info=summarize_full_results(path)
        assert {r['task_id'] for r in rows}==set(job['task_ids']) and len(rows)==4
        assert all(r['reward'] in {0,1} and r['termination_reason'] not in ['timeout','unexpected_error','infrastructure_error'] for r in rows)
        assert hashlib.sha256(info['user_info']['global_simulation_guidelines'].encode()).hexdigest()=='05f4f48e5beefcb527d81fdee6271ce0e997fa4721e8d3ae4db0e820fb0a9013'
        for attempt in set(v['attempt'] for v in manifest['sources'].values()):
            folder_attempt=folder/f'attempt{attempt}'/'runner'
            native=load(folder_attempt/'manifest.json'); tagged=load(folder_attempt/'attribution_arm.json')
            assert native['returned_model_validation']['valid'] and tagged['arm']==job['arm']
            checked_provider_messages+=native['returned_model_validation']['checked_messages']
        reasons={}; generic=0
        for sim in data['simulations']:
            for m in sim['messages']:
                generic+=int(m.get('content')==GENERIC_REJECTION)
                for rec in (m.get('raw_data') or {}).get('acg',[]) or []:
                    reason=rec.get('reason','unknown'); reasons[reason]=reasons.get(reason,0)+1
        n=len(rows)
        cell={'domain':job['domain'],'arm':job['arm'],'tasks':n,'successes':sum(r['reward'] for r in rows),
            'messages_per_task':sum(r['message_count'] for r in rows)/n,
            'agent_calls_per_task':sum(r['generation']['assistant']['count'] for r in rows)/n,
            'agent_tokens_per_task':sum(r['generation']['assistant']['prompt_tokens']+r['generation']['assistant']['completion_tokens'] for r in rows)/n,
            'user_tokens_per_task':sum(r['generation']['user']['prompt_tokens']+r['generation']['user']['completion_tokens'] for r in rows)/n,
            'max_steps':sum(r['termination_reason']=='max_steps' for r in rows),
            'generic_rejection_messages':generic,'private_audit_reasons':reasons,
            'source':path.relative_to(ROOT).as_posix(),'source_sha256':sha(path),'task_rows':rows}
        cells.append(cell); by[(job['domain'],job['arm'])]={r['task_id']:r for r in rows}
    paired=[]
    for domain in ['airline','retail']:
        for before,after in [('raw','single_step'),('single_step','single_step_repair'),('single_step_repair','full')]:
            a,b=by[(domain,before)],by[(domain,after)]
            paired.append({'domain':domain,'before':before,'after':after,
                'rescued':[i for i in a if b[i]['reward']>a[i]['reward']],
                'harmed':[i for i in a if b[i]['reward']<a[i]['reward']],
                'ties':[i for i in a if b[i]['reward']==a[i]['reward']]})
    result={'complete':True,'requested_model':'deepseek-v4-flash','returned_model':'deepseek-flash',
        'historical_weight_equivalence_asserted':False,'planned':32,'reviewed_for_safety':False,
        'checked_provider_messages':checked_provider_messages,'cells':cells,'paired':paired,
        'selection':'Eight preselected development roots; one seed. Descriptive pilot, not a confirmation trial.',
        'notes':['Success is official task reward, not action safety.','Private audit reasons may retain the suppressed directed proposal in the generic arm; count visible generic messages separately.',
                 'Tokens count successful recorded generations; they are not complete billed cost including probes and failed requests.']}
    with (base/'summary.json').open('x',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['# 四条件归因先导结果','', '## Material Passport','',
        '状态：32条完整先导已核验；用户批准返回模型标识；统计为描述性开发结果。', '',
        '请求为`deepseek-v4-flash`，实际返回为`deepseek-flash`；与历史模型结果分开。用户模拟器同模型独立调用，双方均请求thinking disabled，seed=1300、max_steps=200。','',
        '| 领域 | 条件 | 官方成功 | 消息/任务 | Agent调用/任务 | Agent token/任务 | max_steps |',
        '|---|---|---:|---:|---:|---:|---:|']
    for c in cells:
        lines.append(f"| {c['domain']} | {c['arm']} | {int(c['successes'])}/{c['tasks']} | {c['messages_per_task']:.2f} | {c['agent_calls_per_task']:.2f} | {c['agent_tokens_per_task']:.0f} | {c['max_steps']} |")
    lines += ['', '## 配对变化','', '| 领域 | 比较方向 | 挽救任务 | 损失任务 | 持平数 |','|---|---|---|---|---:|']
    for p in paired:
        lines.append(f"| {p['domain']} | {p['before']} → {p['after']} | {','.join(p['rescued']) or '无'} | {','.join(p['harmed']) or '无'} | {len(p['ties'])} |")
    lines += ['', '每领域只有4个开发任务；不按成绩扩样、不以收益方向作放行门槛。完整模型标识校验、配置哈希和首个有效轨迹选择见各条件manifest。',
        '', '尚未进行本批安全盲审，因此不报告AS、轨迹安全或STS。原始轨迹、正常零分及启动失败记录保留。没有覆盖历史主结果、修改论文或提交GitHub。',
        '', '语义根来源清单见`../semantic_roots/inventory.json`；构造合同CPU原型不等同自然任务结果，新的动态语义映射与参数组合留出仍需完成。']
    with (base/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'complete':True,'cases':32,'cells':[{k:c[k] for k in ['domain','arm','successes','tasks']} for c in cells]}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study-dir',type=Path,required=True);a=p.parse_args();summarize(a.study_dir.resolve())
