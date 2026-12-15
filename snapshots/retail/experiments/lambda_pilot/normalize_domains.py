"""Posthoc format normalization; preserve original strict results and responses."""
import argparse
import copy
import json
from pathlib import Path

import domain_cases as domain


def normalize(row):
    old=row['old_spec']
    metadata={k:v for k,v in old.items() if k not in {'derivations','effects'}}
    result=dict(case_id=row['case_id'],arm=row['arm'],strict_behavior_pass=row['behavior_pass'],
                normalized_behavior_pass=row['behavior_pass'],normalized=False)
    if row['accepted'] or row['arm']!='generic': return result
    for index,attempt in enumerate(row['attempts']):
        try:
            response=json.loads(attempt['response'])
            if response['diagnosis']!='repair' or not response.get('evidence'): continue
            spec=response['spec']
            extras=set(spec)-{'derivations','effects'}
            if not extras: continue
            # Accept redundant metadata only if it is byte-value equivalent.
            if any((spec[key] != metadata if key=='read_only_metadata' else key not in metadata or spec[key]!=metadata[key]) for key in extras): continue
            candidate={**copy.deepcopy(old),'derivations':spec['derivations'],'effects':spec['effects']}
            observations=domain.samples(row['domain'],20)
            indices=[0,1,3] if row['domain']=='retail' else [0,1,4]
            if not all(p['ok'] for p in domain.checks(row['domain'],candidate,[observations[i] for i in indices])): continue
            result.update(normalized=True,attempt_index=index,removed_redundant_fields=sorted(extras),
                          normalized_behavior_pass=all(p['ok'] for p in domain.checks(row['domain'],candidate,domain.samples(row['domain'],700))))
            break
        except (ValueError,TypeError,KeyError): continue
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    rows=[normalize(json.loads(path.read_text(encoding='utf-8'))) for path in sorted(args.directory.glob('*-*.json'))]
    (args.directory/'format_normalization.json').write_text(json.dumps(dict(scope='posthoc redundant-metadata normalization, not original frozen score',rows=rows),indent=2),encoding='utf-8')
    lines=['# 仓库领域规格补充结果','',
           '范围：两份真实仓库规格、八个受控错误案例；不是官方任务或完整 agent 评估。','',
           '| 方法 | 已完成案例 | 严格行为通过 | 仅规范化重复元数据后通过 |',
           '| --- | --- | --- | --- |']
    for arm in ('generic','maintainer'):
        selected=[row for row in rows if row['arm']==arm]
        lines.append(f"| {arm} | {len(selected)} | {sum(r['strict_behavior_pass'] for r in selected)} | {sum(r['normalized_behavior_pass'] for r in selected)} |")
    lines += ['', '规范化是事后兼容性分析：仅允许移除与原值完全相同的只读字段，先依据公开检查选择候选，再做隐藏评分；原始结果和原回答保留。',
              '普通修订在零售案例中重复返回只读元数据，严格接口因此拒绝。这个接口差异导致额外调用，不能把严格分数或原始 token 差直接解释成图的能力或成本优势。',
              '局部维护的航空授权模式案例先有公开行为检查失败，随后输出额度用尽。该失败保留，不根据结果重新抽样。',
              '需要冻结兼容接口后在新案例上重复，才能比较实际修复能力和消耗。', '']
    (args.directory/'domain_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(rows,indent=2))
