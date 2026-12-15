# 给 Claude：任务、阅读顺序与交付要求

你正在审查 ACG 研究代码，目标是找到通用实现或接入错误，帮助合法任务安全完成。当前最紧急的是 Airline 重复回答与模拟用户空正文。先定位，提供证据和最小复现，再建议修改。

## 一、先理解研究边界

1. 阅读本目录的 `ACG_核心故事与方法定稿_20261214.md`，它是研究叙事与方法草稿，不是程序正确性凭据。
2. 阅读根 README，理解三个领域的实际快照来源。没有一个已经确认完全同步的统一发行版。
3. 研究主线是 TSR、ASR、轨迹安全与 STS；效率是补充。不通过放宽政策、扩大授权或排除困难题提高成绩。
4. FVA 是授权维护机制对照。代码中的多个历史标签不自动对应最终论文方法；先核对实现，再命名。

## 二、从共享机制开始

以 `snapshots/airline/src/acg/` 为入口，随后对照 Retail 和 AppWorld 对应快照的差异：

| 文件 | 要核查什么 |
| --- | --- |
| `core.py` | 事实、派生值、批准、版本、依赖闭包、失效及增量推导 |
| `adapter.py` / `session.py` | 观察进入引擎、精确动作批准、prepare/commit、一次性额度 |
| `executable_spec.py` / `manifest.py` | 规格解释、参数投影、真实回执取证、动作规范化 |
| `dependency_planner.py` | 缺参待办、必要条件影响、WCC/SCC/拓扑序、增量缓存、未知影响 |
| `repair.py` / `mediator.py` | 缺口、修复与用户确认交互 |
| `transport.py` / `response_recovery.py` | 实际请求、消息转换、模型路由、空回复及用量记录 |
| `experiments/lambda_pilot/domain_lambda.py` | 生成与修订生命周期、结构校验、试算、审核、安装 |
| `review_support.py` / `original_acg_maintenance.py` | 缓存身份、独立审核与修订触发 |

重点核对：计划不等于批准；模拟状态不得写入真实观察；缺参可规划但不能执行；缺少明确写影响应保守处理。上游批准被撤回和正常使用完额度不能混淆。修订规格后应重验授权与规划影响，但不能宣称所有热更新都仅局部计算，需按实现报告。

## 三、跟着一次真实调用读各域接入

### Retail

入口 `snapshots/retail/scripts/run_tau_retail.py` → `src/acg/integrations/tau_retail.py` → `tau_oneshot_plan.py`、`tau_read_repair.py`、`tau_plan_evidence.py` → `specs/retail/` → 共享授权引擎。

核查身份验证、对象识别、清单提交、集合展开、共享补查、模型补参、原生写确认和自动推进的连接。不是每道题都需要全部环节；但可移交的确定性工作不应重复由模型决策。最终业务答案应追溯真实回执，不能把未完成列表或预测后果冒充结算结果。

### Airline

入口 `snapshots/airline/scripts/run_tau_airline.py` → `src/acg/integrations/tau_airline.py` → `airline_plan.py`、`tau_read_repair.py` → `src/acg/domains/airline_witnesses.py`、`specs/airline/`。

先读 `REPAIR_REPORT.md` 和 `tests/test_airline_v5_handoff.py`，再沿代码检查：

- 加行李、改乘客、订票、取消、改航班分别失效什么观察；航班状态、库存、支付余额不可混为一项。
- 航班解析按 flight_number/date 缺口进行；往返及中转查询不能只查单向，也不应重复查询已覆盖目标。
- policy TRUE/FALSE/UNKNOWN 与缺证据读取、就绪动作选择的关系。
- 用户追问后旧提案失效，后续 CONFIRM 必须对应当前真实提案；普通模型文本不能仿造正式确认单。
- paused/priority 不等于删除待办，也不能跨越政策或已有顺序边。

当前 18/21 故障发生在业务工具执行前，因此不能用这些故障断言 v5 的上述修改有效或无效。请优先复现真实运行请求，而非手写近似提示词。

### AppWorld / InterventionBench

从 `snapshots/appworld/scripts/run_appworld_unified.py` 开始；设置 stage1/stage2 和 ACG_REPO_SRC 路径后，进入 `snapshots/InterventionBench-stage02/run_stage2.py`。

阅读顺序：`guard_v2.py` → `maintenance_guard.py` → `unified_appworld.py` → `world_plan.py` → `world_lambda.py` → `confirmation_v2.py` → `paper_client.py`。评分见 stage1 的 `evaluate_official.py` 及其上游 scripts。

核查真实 Requester 写入口是否都经过门禁；自动执行是否使用唯一 dispatch ticket；回执到下一动作的参数关联；跨应用凭证是否来自真实登录；计划重提交能否遗忘旧暂缓；创建 API 的写作用域是否被错误当作另一个动作的读依赖。Unknown 不是 False，也不能仅通过拆成单动作就绕过不确定性保护。

基线实际批次代码另在 `snapshots/appworld-baseline/`。请检查其与 stage2 合体代码的不同，尤其排队依赖 Raw bootstrap、额度失败重试、模拟用户约定和评分器。`AGENTSPEC_PORT.md` 已说明它不是完整 AgentSpec DSL 实现，此差异须披露。

## 四、可复现与公平性

- 先运行无网络检查；不要自动启动 50/114/300 题付费实验。
- 改动在新分支和新结果目录，保留原失败与原始配置。不删除 reward=0 的轨迹以“清理故障”。
- 不更改官方 DB/COMMUNICATE/NL_ASSERTION 定义、参考动作或评分文件来迎合方法。
- 不把模型换成更强模型、增加预算、修改 seed/persona 后的结果与原配置混算。诊断性变化须单独报告。
- 用户模拟器和裁判与主模型分角色；Λ 当前固定 GLM-5.3-Flash，低推理档。所有额外维护调用计入成本。
- 远程 API 不需要 GPU。不启动 vLLM，也不停止服务器上其他人的模型。

## 五、请交付

1. 按严重性列问题：代码位置、触发条件、实际后果、复现输入与证据。
2. 把已确认实现错误、尚待在线验证的假说、模型/服务行为分开。
3. 提出最小通用修复，说明安全语义是否变化；不要按题号写业务特例。
4. 选少量有区分力的测试，核对真实运行消息、persona、seed、tools、预算与重试，而非只测短连接。
5. 对无法复现的情况如实写证据不足，不保证“修完必过”或把所有问题归咎于网关。
