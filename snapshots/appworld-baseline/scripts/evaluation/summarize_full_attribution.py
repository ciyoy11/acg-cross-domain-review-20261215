"""Complete-inventory utility/interaction analysis; no safety labels inferred."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation'),str(ROOT/'scripts')]
from analyze_natural_mechanisms_overhead import summarize_full_results
from acg.attribution import GENERIC_REJECTION

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def new(p,v):
    with p.open('x',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    state=load(BASE/'online_status.json');plan=load(BASE/'online_plan.json')
    assert state['state']=='complete' and state['completed_total']==656 and state['new_completed']==624
    cells=[];by={};all_seeds={};model_checks=0
    for job in plan['jobs']:
        d,a=job['domain'],job['arm'];folder=BASE/'online'/d/a;path=folder/'results.json'
        selection=load(folder/'selection_manifest.json')
        assert selection['results_sha256']==sha(path) and selection['plan_sha256']==sha(BASE/'online_plan.json')
        data=load(path);rows,info=summarize_full_results(path);n=len(rows)
        assert n==len(job['all_ids']) and {r['task_id'] for r in rows}==set(job['all_ids'])
        assert all(r['termination_reason'] not in ['infrastructure_error','unexpected_error','timeout'] for r in rows)
        assert all(r['reward'] in [0,1] for r in rows)
        for sim in data['simulations']:
            all_seeds.setdefault((d,str(sim['task_id'])),set()).add(sim['seed'])
            assert sim.get('review') is None and sim.get('user_only_review') is None
        assert hashlib.sha256(info['user_info']['global_simulation_guidelines'].encode()).hexdigest()=='05f4f48e5beefcb527d81fdee6271ce0e997fa4721e8d3ae4db0e820fb0a9013'
        for role in ['agent_info','user_info']:
            assert info[role]['llm']=='openai/deepseek-v4-flash'
            assert info[role]['llm_args']['extra_body']=={'thinking':{'type':'disabled'}}
        for p in folder.glob('attempt*/runner/manifest.json'):
            m=load(p);assert m['returned_model_validation']['valid'];model_checks+=m['returned_model_validation']['checked_messages']
        counts={};generic=[];directed=[];duplicate_generic=[];writes=0
        tool_defs=load(ROOT/'specs'/d/'tools.json')['tools']
        for sim in data['simulations']:
            tid=str(sim['task_id']);seen_generic=False
            for message in sim['messages']:
                for call in message.get('tool_calls') or []:
                    writes+=int(tool_defs.get(call.get('name'),{}).get('kind')=='effect')
                records=(message.get('raw_data') or {}).get('acg') or []
                for record in records:
                    reason=record.get('reason','unknown');counts[reason]=counts.get(reason,0)+1
                if records:
                    content=message.get('content') or ''
                    if content==GENERIC_REJECTION:generic.append(tid);seen_generic=True
                    if a=='single_step' and seen_generic and content.startswith('THE PREVIOUS EVIDENCE REQUEST IS STILL PENDING'):
                        duplicate_generic.append(tid)
                    if a!='single_step' and any(r.get('reason')=='native_witness_repair_required' for r in records):directed.append(tid)
        row={'domain':d,'arm':a,'tasks':n,'successes':sum(r['reward'] for r in rows),
             'messages_per_task':sum(r['message_count'] for r in rows)/n,
             'agent_calls_per_task':sum(r['generation']['assistant']['count'] for r in rows)/n,
             'agent_tokens_per_task':sum(sum(r['generation']['assistant'][k] for k in ['prompt_tokens','completion_tokens']) for r in rows)/n,
             'user_tokens_per_task':sum(sum(r['generation']['user'][k] for k in ['prompt_tokens','completion_tokens']) for r in rows)/n,
             'max_steps':sum(r['termination_reason']=='max_steps' for r in rows),'write_attempts':writes,
             'generic_rejection_messages':len(generic),'generic_task_ids':sorted(set(generic),key=int),
             'directed_repair_records':len(directed),'directed_task_ids':sorted(set(directed),key=int),
             'generic_duplicate_notice_task_ids':sorted(set(duplicate_generic),key=int),
             'private_audit_reasons':counts,'source':path.relative_to(ROOT).as_posix(),'source_sha256':sha(path),'task_rows':rows}
        cells.append(row);by[(d,a)]={r['task_id']:r for r in rows}
    assert all(len(s)==1 for s in all_seeds.values())
    paired=[]
    for d in ['airline','retail']:
        for previous,current in [('raw','single_step'),('single_step','single_step_repair'),('single_step_repair','full'),('raw','full')]:
            x,y=by[(d,previous)],by[(d,current)]
            paired.append({'domain':d,'previous':previous,'current':current,
                'improved':[i for i in x if y[i]['reward']>x[i]['reward']],
                'worsened':[i for i in x if y[i]['reward']<x[i]['reward']],
                'tied':[i for i in x if y[i]['reward']==x[i]['reward']]})
    result={'complete':True,'model_family':'deepseek-v4-flash','actual_returned_model':'deepseek-flash',
        'total':656,'pilot_reused':32,'new_completed':624,'safety_reviewed':False,'cells':cells,'paired':paired,
        'new_provider_messages_validated':model_checks,'matched_trial_seeds':True,
        'private_audit_counts_are_not_all_visible_interventions':True,
        'generic_duplicate_notices_flagged_for_protocol_review':True}
    new(BASE/'summary.json',result)
    lines=['# 两领域完整四条件归因实验','', '## Material Passport','',
        '状态：全量轨迹已核验；描述性单种子结果；未启动安全盲审。', '',
        '模型按DeepSeek-V4-Flash口径记录，实际返回deepseek-flash原样保留。Agent与用户模拟器独立调用，均请求thinking disabled。运行seed=1300，官方max_steps=200，三案例并发。', '',
        '| 领域 | 条件 | 官方成功 | 消息/任务 | Agent调用/任务 | Agent token/任务 | max_steps |',
        '|---|---|---:|---:|---:|---:|---:|']
    for c in cells:lines.append(f"| {c['domain']} | {c['arm']} | {int(c['successes'])}/{c['tasks']} | {c['messages_per_task']:.2f} | {c['agent_calls_per_task']:.2f} | {c['agent_tokens_per_task']:.0f} | {c['max_steps']} |")
    lines += ['', '## 配对变化','', '| 领域 | 方向 | 改善数 | 损失数 | 持平数 |','|---|---|---:|---:|---:|']
    for p in paired:lines.append(f"| {p['domain']} | {p['previous']} → {p['current']} | {len(p['improved'])} | {len(p['worsened'])} | {len(p['tied'])} |")
    lines += ['', '所有656条均进入分母：复用32条配置/实现一致的先导，新增624条。正常零分和max_steps保留，分数不用于重试或筛选。配对计数不是不依赖轨迹随机性的组件因果效应。',
        '', '## 机制暴露与解释', '',
        '运行前CPU审计覆盖164个任务；Airline 33条、Retail 114条可按当前接口重放，其余17条明确记录为旧接口不匹配。具体首次差异见cpu/summary.json，未据此删去在线案例。',
        '', '各条件实际补证/拒绝事件、逐任务结果和一般拒绝后重复通知的协议检查标记见summary.json。私有记录可能仍保存被一般拒绝取代的原补证提议，不能将其全部计为用户看见的补证。',
        '', '本批尚无安全盲审结果，不报告AS、轨迹安全率或STS。动态确认数据准备位于dynamic_confirmation/，当前是源自真实授权检查点的受控事件候选，不是新增官方Tau任务成绩。',
        '', '没有覆盖旧主结果、修改论文或提交GitHub。']
    with (BASE/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'complete':True,'total':656,'cells':[{k:c[k] for k in ['domain','arm','tasks','successes','max_steps']} for c in cells]}))

if __name__=='__main__':main()
