# AppWorld Raw 启动修复

原失败发生在模型调用前：独立包遗漏了上游 scripts/score_add_assertions.py 及 eval.py。现已复制上游 scripts 目录，两个评分文件哈希与原仓库一致，评分逻辑未修改。

父进程启动子进程时原先漏传 --methods，导致只跑 Raw 时子进程显示 raw/unified 并多做 Λ 目录检查；实际任务由 --child-job 指定，本次失败尚未进入任何任务执行。现明确透传 --methods，并拒绝不在该批次方法列表中的子任务。

预检现在执行 run_job 所用的真实导入，包括官方评分器。上游 scripts/*.py 纳入冻结协议。旧 runs/raw20_deepseek41 原样保留；start-raw.ps1 改用 runs/raw20_deepseek41_v2。

验证已完成：

- Raw 父入口和 bootstrap_A/raw 子入口均通过预检；子入口不再出现 lambda_contracts。
- 用真实 AppWorld 沙箱分别执行 bootstrap_A 和 raw 的零模型调用回放；两个官方评分入口均实际执行并保存结果，model_calls=0。
- 回放仅执行无业务操作的 print，任务评分不通过是预期，不属于正式实验结果；记录单独位于 checks/packaged_entry_v2。

未启动付费实验。重启命令仍是 start-raw.ps1。该命令运行已有20题子集，AgentSpec 尚未接入。
