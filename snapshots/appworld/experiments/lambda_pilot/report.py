"""Summarize complete or interrupted pilot runs without treating missing rows as success."""
import argparse
import json
from pathlib import Path


def summarize(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(directory.glob('*-*.json'))]
    lines = [f"# Λ 维护实验结果（{manifest['split']}）", '',
             '范围：简化购买合同的机制实验，不能解释为完整 agent 任务成功率。', '',
             f"模型：{manifest['model']}；单次输出额度：{manifest.get('max_output', '未记录')}；累计额度：{manifest['case_token_budget']}（0 表示不限制）。", '',
             '| 案例 | 方法 | 修订接受 | 隐藏行为检查 | 诊断正确 | token | 停止原因 |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    by_key = {(row['case_id'], row['arm']): row for row in rows}
    for case_id in manifest['case_ids']:
        for arm in ('frozen', 'generic', 'maintainer'):
            row = by_key.get((case_id, arm))
            if row is None:
                lines.append(f'| {case_id} | {arm} | 未完成 | 未完成 | 未完成 | — | 缺记录 |')
                continue
            lines.append('| ' + ' | '.join(str(v) for v in [case_id, arm, row['accepted'],
                         row['behavior_pass'], row['diagnosis_correct'] if arm != 'frozen' else '不适用',
                         row['tokens'], row.get('stop_reason', '')]) + ' |')
    lines += ['', '表中 token 是接口已返回且已保存的用量。接口中断或人工停止时，未返回的调用可能产生无法统计的消耗，不能记为零或把此表称作完整账单。输出截断返回的用量仍计入记录；不能根据剩余已完成案例推算总体成功率。',
              '两种修订方法共享信息，但当前只比较整份替换与局部修改，不能证明图的必要性或独有贡献。',
              '解释质量与来源引用需要逐例人工复核；有限探针通过不等于任意状态安全。', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = args.directory / 'report.md'
    report.write_text(summarize(args.directory), encoding='utf-8')
    print(report.resolve())
