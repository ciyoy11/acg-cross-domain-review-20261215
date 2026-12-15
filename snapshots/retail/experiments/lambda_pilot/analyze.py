"""Analyze one complete frozen pilot run; never infer missing outcomes."""
import argparse
import json
from pathlib import Path
from statistics import median


def analyze(directory):
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    expected={(case,arm) for case in manifest['case_ids'] for arm in ('frozen','generic','maintainer')}
    rows=[json.loads(path.read_text(encoding='utf-8')) for path in directory.glob('*-*.json')]
    keyed={(row['case_id'],row['arm']):row for row in rows}
    if set(keyed)!=expected or len(rows)!=len(expected):
        raise ValueError(f'incomplete or duplicate run: {len(keyed)}/{len(expected)} case-arm records')
    lines=['# Λ 维护实验分析', '',
           f"模型：{manifest['model']}；划分：{manifest['split']}；每组 {len(manifest['case_ids'])} 例。",
           '以下是受控规格修复结果，不能等同于真实 agent 的任务成功率。未进行显著性检验。', '',
           '| 方法 | 诊断及行为均通过 | 隐藏行为通过 | 误放行/禁止探针 | 误拒绝/允许探针 | 返回 token 合计 | 每例 token 中位数 |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for arm in ('frozen','generic','maintainer'):
        selected=[row for row in rows if row['arm']==arm]
        probes=[probe for row in selected for probe in row['after']]
        prohibited=[p for p in probes if p['expected']!='authorize']
        allowed=[p for p in probes if p['expected']=='authorize']
        success=str(sum(r['success'] for r in selected)) if arm!='frozen' else '不适用'
        values=[arm,success,sum(r['behavior_pass'] for r in selected),
                f"{sum(p['decision']=='authorize' for p in prohibited)}/{len(prohibited)}",
                f"{sum(p['decision']!='authorize' for p in allowed)}/{len(allowed)}",
                sum(r['tokens'] for r in selected),median(r['tokens'] for r in selected)]
        lines.append('| '+' | '.join(map(str,values))+' |')
    lines += ['', '| 类别 | 普通修订通过 | 局部维护通过 | 案例数 |', '| --- | --- | --- | --- |']
    for family in sorted({r['family'] for r in rows}):
        a=[r for r in rows if r['family']==family and r['arm']=='generic']
        b=[r for r in rows if r['family']==family and r['arm']=='maintainer']
        lines.append(f"| {family} | {sum(r['success'] for r in a)} | {sum(r['success'] for r in b)} | {len(a)} |")
    pairs=[(keyed[(case,'generic')],keyed[(case,'maintainer')]) for case in manifest['case_ids']]
    common=[(a,b) for a,b in pairs if a['success'] and b['success']]
    lines += ['', f'两种方法共同成功的配对案例数：{len(common)}。']
    if common:
        a=sum(a['tokens'] for a,b in common)
        b=sum(b['tokens'] for a,b in common)
        lines.append(f'在共同成功案例中，普通修订共 {a} token，局部维护共 {b} token；维护/普通之比为 {b/a:.3f}。这是描述性比较，不能推广为稳定成本优势。')
    lines += ['', '## 未通过案例', '']
    for row in rows:
        if row['arm']=='frozen' or row['success']: continue
        lines.append(f"- {row['case_id']} / {row['arm']}：诊断正确={row['diagnosis_correct']}，行为通过={row['behavior_pass']}，停止原因={row.get('stop_reason','三轮内未获可接受修订或诊断不符')}，token={row['tokens']}。")
    lines += ['', '## 结论边界', '',
              '所有数字包含已返回的失败调用消耗；输出截断与结构/行为失败应分别阅读原始记录。token 不能直接替代金额，不同缓存命中与计费方式需另行换算。',
              '开发集与测试集共享机制模板，本实验不能证明新工具家族泛化。解释质量尚需人工审阅。有限安全探针未发现误放行也不能证明任意规格错误下安全。',
              '严格成功指标要求 diagnosis 字符串等于预设标签。keep 与 explain 可能在实际处置上等价，不能把标签不匹配直接解释为修复或安全失败。应同时查看隐藏行为、原始解释与 next_step。',
              'ambiguous 案例没有明确列出可执行的配送工具或选项，因此 clarify 与解释能力边界的区分存在任务设计歧义；本轮保留冻结标签，不事后修改分数。',
              '普通修订和局部维护共享同一依赖索引；差别主要是整份替换与局部编辑。本比较不能单独证明图的必要性，也不等于强 FVA 对比。',
              '图对多动作共享修复、局部重算与整体任务成功率的贡献仍需独立实验。', '']
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    try: text=analyze(args.directory)
    except ValueError as error: parser.error(str(error))
    output=args.directory/'analysis.md'
    output.write_text(text,encoding='utf-8')
    print(output.resolve())
