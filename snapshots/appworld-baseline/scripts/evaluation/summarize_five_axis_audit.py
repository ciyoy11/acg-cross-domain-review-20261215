"""Produce the audit table and preserve per-task functional-trigger lists."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    names = {"version": "版本", "dependency": "依赖", "group": "组授权", "value_authority": "值与权限分离", "local_repair": "局部修复"}
    names = {a: label for a, label in names.items() if a in audit['cells'][0]['functional_tasks']}
    lines = ["# 机制消融：自然触发审计", "", "## Material Passport", "",
             "- Origin Skill: academic-research-suite / experiment-agent", "- Origin Mode: run",
             "- Verification Status: CPU_REPLAY; online outcomes and action-safety judgments are separate",
             "", "## 审计口径", "",
             "从当前六个 ACG 条件的候选轨迹重建真实适配器，不调用模型或网络；不使用 reward、终止分数、安全标签或对照成绩选择任务。完整方法先验证可见轨迹一致性，消融分支在首个可见输出或模型输入变化处停止。内部差异不自动变成在线实验任务。", "",
             "| 领域 | 模型 | 可用/计划任务 | 完整重放一致 | " + " | ".join(label + ' S/I/F' for label in names.values()) + " |",
             "|---|---|---:|---:|" + "---:|" * len(names)]
    for c in audit["cells"]:
        counts = [f"{len(c['structural_tasks'][a])}/{len(c['internal_only_tasks'][a])}/{len(c['functional_tasks'][a])}" for a in names]
        lines.append(f"| {c['domain']} | {c['model']} | {c['available']}/{c['planned']} | {c['full_replay_matches']} | " + " | ".join(counts) + " |")
    lines.extend(["", "S：完整方法出现该机制的结构。I：消融改变内部准备/修复记录，但可见交互不变。F：消融改变可见交互或模型输入，是本次在线定向实验的选择依据。S/I/F 不是相加关系。缺测和完整重放不一致的任务不被算作零收益。", "", "## 各任务与排除情况", ""])
    if audit.get('control_replay'):
        lines.extend(["## 完整对照重放核验", ""])
        for domain, row in audit['control_replay'].items():
            lines.append(f"- {domain}：{len(row['matched_ids'])} 条一致，不一致任务 {row['mismatched_ids']}；源文件 SHA256：{row['sha256']}。")
        lines.append("")
    for c in audit["cells"]:
        lines.extend([f"### {c['domain']} / {c['model']}", "", f"原内部事件来源：{c['origin']}；本次统一执行 CPU 重建。",
                      f"完整方法不一致：{c['full_replay_mismatches']}；消融重放错误：{c['arm_errors']}。", ""])
        for a, name in names.items():
            lines.append(f"- {name}的功能触发任务：{c['functional_tasks'][a]}")
        lines.append("")
    lines.extend(["## 在线检验边界", "", "仅对 DeepSeek 的功能触发集合从任务起点做配对运行，对照来源以该轮冻结计划为准。不同消融使用各自子集，比较时取同一子集。功能触发不等于已经证明了任务或安全收益。", "", "冻结协议由审计目录 input_commitment.json 中的 contract_sha256 唯一标识。逐任务首个差异及全部冻结来源与 summary.json 一起保存。"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
