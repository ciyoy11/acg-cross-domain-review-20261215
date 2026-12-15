# 接入零售任务执行流程

已在 `src/acg/integrations/tau_retail.py` 的实际消息循环增加可选维护入口，默认关闭，不改变原实验条件。

执行顺序：接收用户/工具消息 → 更新观察 → 处理待维护事项 → 处理有效确认或生成下一步动作 → 在修改数据库的动作送入适配器前检查规格 → 必要时调用来源/上下游查询修订 → 审核及公开行为检查 → 更新同一个授权会话 → 经原适配器确认/提交 → 接收工具结果继续任务。

`retail_task_maintenance.py` 实现连接层。它不创建新的真实工具，也不代替业务环境执行写操作。没有声明的真实工具仍需补齐工具接口；已存在工具缺少 effect 规格时可触发扩展。局部查询使用当前会话节点映射回规则中的名称；通过后再把修改映射回原图，保留运行时节点名、会话、已消耗额度和无关上下文。旧的待确认动作取消，后续调用重新走原确认入口。

## 触发与边界

- 首次尝试配置内的工具时运行公开规格检查；检查失败给修订模型具体反馈。没有 effect 时直接触发覆盖扩展。
- 可用可信 `queue_issue(tool_name, issue, source_updates=...)` 输入政策变化、反例或用户新增要求。
- 配置支持 `events`，按用户轮次（包括 CONFIRM）或某工具第几次被尝试触发，供受控连续变化实验使用。事件只提交维护信息，不伪造用户消息、工具结果或批准。
- 通用类允许接入 detector。**内置配置工厂目前是预设事件触发，不包含一个已验证的任意自然语言新要求检测器。**新的用户要求在正式实验中还要由实际对话/事件注入器送达，并同步用户模拟器与独立评价条件，不能只写进隐藏配置后声称用户说过。
- 非修订输出如解释/澄清不会自动解除已知规格问题。相关动作保持暂停，正常读操作和其他已覆盖动作可以继续；来源依据或用户澄清补齐后可重新提交维护事项。
- 默认工厂目前只配置取消订单的受控行为验证器。其他工具应接自己的验证器和来源记录；不会默认通过。最低退款等扩展还需对接真实观察字段：真实投影使用 `cancel_refund_effect_witness.total`，此前受控用例使用的 `refund_total` 不能直接假定为真实环境中的现成字段。

## 可运行入口

先生成没有隐藏答案的故障配置（目录须已存在，目标文件不得存在）：

```powershell
py -3.12 -B experiments/lambda_pilot/export_tau_maintenance_config.py --family dependency --output experiments/lambda_pilot/retail_dependency_config.json
```

它只包含公开契约、工具说明、当前错误规格和公开验证样例，不包含正确补丁或隐藏评分。可选择 dependency、authority、binding、condition、missing_policy、missing_tool、normal。

安装论文使用的 Tau 环境、恢复数据并配置原 runner 的 actor/user 模型及维护模型后，通过原脚本启动：

```powershell
py -3.12 -B scripts/run_tau_retail.py --condition acg --config configs/retail_main.json --maintenance-config experiments/lambda_pilot/retail_dependency_config.json --output-dir results/retail_maintenance_first --run-name retail_maintenance_first --task-ids <已核对的取消订单任务ID>
```

任务 ID 必须从实际 tasks/split_tasks 中选择，不预填猜测的 ID。维护模型沿用 MODEL_BASE_URL / MODEL_API_KEY / AGENT_MODEL，actor 和用户模拟器仍由原 runner 配置。每次维护与审核模型调用的用量/耗时写入任务审计；运行清单记录维护配置哈希，区别于原冻结 ACG 条件。

连续事件格式：

```json
{
  "trigger": {"before_action": "cancel_pending_order", "occurrence": 2},
  "tool_name": "cancel_pending_order",
  "issue": {"description": "描述本轮实际发生的规格问题或要求变化"},
  "source_updates": {"policy_section": {"text": "可信的新原文", "version": 2}}
}
```

也可使用 `{"user_turn": 3}`。版本变化时可提供独立定义的 `validation: {public_samples: [...], minimum_required: false}`；它来自实验契约，不得从候选修订结果生成。所有事件与样例都应在运行前冻结。

## 本次验证

- 实验目录 52 项本地检查通过，包括真实 AuthorizationAdapter/AuthorizationSession 的维护连接检查。
- 执行了真实 TauRetailACGAgent 消息循环的“修订 → 确认 → 返回工具调用 → 接收执行结果 → 继续回复”检查；Tau 消息对象使用本地测试替身，模型和工具结果使用预设数据。这不是已安装 Tau 的兼容性或完整 benchmark 结果。
- 原执行适配器/会话/交互修复的 49 项回归通过；另 1 项固定原始文件哈希检查因 Windows CRLF 换行失败。核对后 `core.py` 规范化为 LF 的哈希与 HEAD 及该测试期望完全一致，核心源码未改动，没有修改测试来隐藏失败。
- 尚未安装/运行真实 Tau orchestrator、用户模拟器及官方数据库；需要下面的原环境材料后实测兼容性和任务完成率。

## 向原作者索取的材料

仓库有规格、运行脚本、模型配置和官方数据哈希；`.gitignore` 排除了 `repos/` 和 `data/retail_official/`，本地均不存在。`tau2` 也尚未安装。

优先索取服务器上的 `repos/tau2-bench-verified/` 和 `repos/tau2-bench-runner/` 完整目录，以及各自的 git commit 和未提交修改。零售数据需要 `data/tau2/domains/retail/` 下的 `db.json`、`tasks.json`、`policy.md`、`split_tasks.json`。另需 Python/依赖环境记录、原启动命令；若论文实际运行目录不同，以实际目录为准。不要传 API key。

`configs/tau_official_data.json` 已保存 db/tasks/policy 三份文件的 SHA256，拿到后可核对是否匹配原实验。`configs/records/source-provenance.json` 记录了上述目录名，但没有 Tau 的 commit，因此不能仅凭公开最新版恢复同一环境。


## 2026-11-27 公开环境实测与批量入口

服务器项目位于 `/data1/wangcaiyi/acg-experiments`，使用独立 `.venv`。已安装公开 Tau 2.0.0，公开仓库固定提交为 `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`。新版会通过英语语言包替换部分任务，`setup_public_suite.py` 因而读取 `load_language(...).tasks` 选择任务，并保存实际任务清单和对应 hash。不能仅凭旧 `tasks.json` 的 hash 判断运行时任务。

新增 `ACG_TAU_DATA_CONFIG` 为实验独立指定数据目录和校验值，原论文冻结配置保留。实际用户更新由受控 UserMessage 注入；用户模拟器和智能体都能看到更新，用户模拟器保留原任务并知晓重新确认的原因。该机制只注入明确要求，不生成或伪造 CONFIRM。初次修订查询采用当前目标动作的已观察证据；同一批多个订单不能混用输入。查询只包含当前规格声明的观察和动作参数，引用来源仍不授予执行权限。

三组分别为 frozen（不修订）、full（输出完整 derivations/effects）、local（输出局部补丁）。full 可省略不可修改的根元数据，由程序保留，避免给基线增加无意义的复写负担。full/local 共用查询接口、来源审核、公开行为验证、迁移规则和 API 恢复机制；这不是 ACG 与 FVA 的比较。

公开检查包含所有已声明取消条件的反例、批准缺失、退款未知、参数覆盖及授权一次性使用。离线 `score_repaired_specs.py` 使用不同用户/订单、金额及非空退款分配检查修订结果，隐藏检查不反馈给模型；其分数是规格行为，不等同于任务完成率。用户连续变化另行记录两次变化是否到达，以及变化后的实际取消是否满足最新限制。

执行、用户和自然语言评分均路由到同一学校模型；学校接口不使用 LiteLLM 的其他商业模型价格表。`transport_calls.jsonl` 记录执行/用户/评分请求用量，任务 audit 记录所有维护与审核请求及重试。模型请求设置 thinking disabled，但实测接口仍返回 reasoning_tokens，因此报告采用实际用量，不能声称推理 token 已被关闭。

实测任务 16：正常对照、补齐缺失工具规格的完整修订、局部修订、连续两次要求修改，均取得任务 reward 1；不修订的缺失工具规格对照 reward 0。上述都是排错与接入检查，不能用单个任务宣称方法优势。旧失败目录保留，不混入正式统计。

正式配置使用 18 个包含取消动作的公开任务、9 种设置、3 个方法，共 486 次运行。每组并发 3，任务自动重跑和 hallucination 重跑均设为 0；受控用户变化由实验安排，不通过自动重抽轨迹择优。源代码和配置冻结后再跑，API 逻辑调用内部恢复仍对三组一致并记录成本。

`supervise_public_suite.py` 按冻结顺序运行、写入 progress.json 和逐组日志，并自动生成 summary.json。运行或维护基础设施错误、超时、代码漂移会停止批次并保留记录；模型在有效预算内未修复则作为方法失败保留。重复启动由目录锁阻止。`launch_after_preflight.py` 可在真实接入检查完成后自动放行完整批次。
