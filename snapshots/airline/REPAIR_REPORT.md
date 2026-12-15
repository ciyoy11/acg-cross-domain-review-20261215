# Airline v5 适配修复

2026-12-15。从 v4 独立复制代码，未复制运行结果或审核缓存，未修改 v4。

## 已实现

1. 写后按实际影响保留观察：修改乘客不失效航班或用户观察；加行李保留航班状态、价格和余票，仍刷新可能受付款影响的用户记录。订票、取消、改航班失效所涉旧/新航段的余票，保留原生写操作没有修改的状态与公布价格。预订写回执仍按正常入口更新记录。
2. 补查候选按真实缺口过滤：已取得完整记录的航班号和日期不再重复搜索；仍缺余票、价格或状态的目标继续补查。另一航段、另一日期不会因为已找到一段就被跳过。此优化通过可选回调接入共享补查器；未提供回调的领域行为不变。
3. Airline 自动推进使用图内现有政策状态：先选择参数齐全、政策满足的动作；暂留 refuted 动作，UNKNOWN 则继续原有取证门禁。不会将暂时失败直接当作任务取消。所有写仍需原生授权与 prepare/commit 校验。
4. 模型普通文字中的 CONFIRM 邀请也进入既有有界纠正流程：不把文字当批准、不恢复旧授权；模型提交真实候选后程序重验并建立新提案。重复仿写最多内部纠正一次。
5. 同一 Airline 清单接口新增 paused 与 priority：暂停不删除节点，恢复需显式更新；优先级仅在图允许、政策就绪的候选内生效。不通过删除其他待办调整顺序。无优先级时同等候选沿登记顺序，避免随机 UUID 决定先后。

## 验证

- 本目录全套离线测试：98 passed，1 warning，13.80 秒。输出见 validation/pytest.txt。
- 新增16项参数化/流程测试，覆盖写后字段保留、缺口筛选、多航段负对照、余额/余票失效后重查、暂缓/恢复与原子提交、优先级不能覆盖政策、真实确认协议。
- 升舱与行李用例：使用原生只读工具回执建状态，初始优先级更高的行李条件被判 refuted，因此先请求升舱确认；收到 CONFIRM 后原生升舱成功，再取得付款后的用户回执，行李动作进入就绪状态。
- 确认澄清用例：旧提案在用户追问后失效，普通 CONFIRM 邀请被纠正，程序生成不同 proposal ID；新的精确确认才能执行。
- API 调用为0。尚未进行付费在线复测，不报告新的TSR或Token收益。

## 保持不变

core.py、adapter.py、dependency_planner.py、Retail tau_oneshot_plan.py、所有领域规格和模型配置均与v4逐字节一致。官方评分口径不变。变更清单见validation/changes.json。

## 运行

审核预检与运行器的默认输出已统一到本目录 runs/paper_airline_v5，支持断点续跑。

```powershell
& 'D:\iclr\Authorization-Closure-Graphs-review\.venv-tau\Scripts\python.exe' -X utf8 'D:\iclr\ACG-airline-repair-v5-20261215\probe_lambda_reviews.py'
```

预检通过后，复测四题：

```powershell
& 'D:\iclr\Authorization-Closure-Graphs-review\.venv-tau\Scripts\python.exe' -X utf8 'D:\iclr\ACG-airline-repair-v5-20261215\run_airline_resumable.py' --methods acg --tasks 18 21 22 23
```

在线运行仍需人工输入API密钥；本轮未启动任何在线作业。
