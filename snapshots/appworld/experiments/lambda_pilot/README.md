# Λ 维护实验原型

按宗旨 C 实现的最新功能入口见 [领域 Λ 构建、修复与执行接入](D:/iclr/Authorization-Closure-Graphs-review/experiments/lambda_pilot/宗旨C_功能实现说明.txt)，配置示例为 `domain_example.json`。这版已接入自然任务 agent 的消息处理与 ACG 执行路径；本地流程检查不等同于真实模型效果实验。下述早期实验和结果保留为历史记录。

2026-11-30 用户确认的后续工作依据：[宗旨 C：Λ与ACG的职责](D:/iclr/Authorization-Closure-Graphs-review/experiments/lambda_pilot/宗旨C_Lambda与ACG的职责.txt)。原始运行记录与阶段决策见[实验日志索引](D:/iclr/Authorization-Closure-Graphs-review/experiments/lambda_pilot/实验日志索引.txt)。下文保留各早期阶段的说明，其历史实现边界不能直接视为最新状态。

通过来源查询、上游/下游依赖追踪进行局部修订的新实现见 [实现说明](D:/iclr/Authorization-Closure-Graphs-review/experiments/lambda_pilot/GUIDED_REVISION.md)。入口为 `guided_revision.py`，来源记录与 ACG 分离；已完成本地流程检查，尚未运行模型实验。

首轮运行结果、失败解释与范围核验见 [首轮实验报告](D:/iclr/Authorization-Closure-Graphs-review/experiments/lambda_pilot/FIRST_ROUND_REPORT.md)。

这是一套**受控机制实验**，用于先验证模型修订、程序化检查和评分的连接。它调用仓库现有 `AuthorizationClosureEngine`，不调用完整 agent，也不执行真实外部写操作。

## 已实现与边界

- 6 个开发案例、24 个测试案例；错误包括遗漏派生输入、错误授权模式、资源绑定和业务条件，扩展包括缺工具规格与缺新约束。
- 六类控制：正常、缺事实、缺批准、明确禁止、需求有歧义、实际缺工具能力。
- 原规格、普通模型修订、局部维护三组；两种模型方法均最多三轮，每例各限 16,000 累计 token。
- 模型只看政策、工具说明、当前规格、公开反馈与依赖索引。隐藏评分不会返回给模型。
- 评分使用独立 Python 合同判定，不用候选 Λ 自己决定标准答案。允许/禁止、过期确认与一次性执行均检查。
- 保存候选前后差异、原始模型回答、反馈、模型返回版本和 token、源码哈希；输出目录存在时拒绝覆盖。

**当前不是完整计划的最终实现**：案例使用明示的简化购买合同，不是 Airline/Retail 自然任务；开发与测试共享机制模板，隐藏探针改变对象与数值，不能据此声称未见工具家族泛化。合理解释的内容质量仍需人工复核。还没有实现线上 Λ 热更新、跨动作授权迁移，以及图复用的性能实验。每个候选在隔离的新引擎中验证，不会改动真实会话。此阶段不能报告整体 agent 成功率或形式安全保证。

`migration.py` 提供独立的实验迁移函数：在复制的引擎中编译新规格，通过新旧依赖闭包使受影响绑定失效，取消受影响的预留，保留无关绑定与已消耗额度，然后重新推导。调用者只有在策略含义检查和迁移检查通过后才能替换当前引擎；当前模型 runner 尚未自动接入该函数。它不能自行证明候选 Λ 的语义正确。用下面的命令验证同值规则变化、无关确认、待执行动作及额度保护：

```powershell
py -3.12 -B experiments/lambda_pilot/test_migration.py
```

`maintenance.py` 的 `MaintenanceSession` 把提案应用、外部检查与迁移连接成事务：调用 `submit(proposal, arm, expected_revision=...)`，检查器明确返回 `accepted=True` 后才替换引擎；旧版本提案被拒绝，检查失败保持旧状态，补查/询问/解释不修改 Λ。检查器接收候选和提案的副本，不能修改当前状态。检查器由应用提供，须负责政策覆盖、引用来源与扩展权限审核；这个入口本身不证明自然语言 policy 已被完整实现，也尚未接入自然任务 agent。

第一次冻结测试暴露了修复接口失败时仍用已过时规格评分的风险。后续事务入口新增 `mark_issue(effect_names, reason)`：对可信新政策、工具变更或反例已经指出需要复查的动作暂停授权，调用者必须通过 session 的 `prepare/commit` 执行。外部检查器在验证修复后返回 `resolved_effects` 才能解除对应暂停；模型自身的提案不能解除。未知但尚未发现的规则错误仍不能靠这一机制自动识别。该保护尚未合入已冻结的模型 runner，因此原始测试误放行结果保持不变；不能据模块测试声称整批测试已修复。

后续 `replay_transaction.py` 可把已保存的提案接入该入口，离线回放暂停、验证、迁移及模拟的新确认事件：

```powershell
py -3.12 -B experiments/lambda_pilot/replay_transaction.py results/lambda_pilot/你的运行目录
```

它从公开失败探针或受控案例中明确编码的新要求事件触发复查，不用隐藏探针结果触发；这不是通用自然语言变化检测器。候选只用公开检查验证。隐藏探针仅用于最终评分。需要重新确认的状态会显式模拟确认事件，因此不能声称用户成本为零；重新确认的正确性仍须真实交互验证。回放同时给原规格组施加相同暂停保护，以显示保守阻塞本身的作用，不把它宣传为图独有的安全提升。

```powershell
py -3.12 -B experiments/lambda_pilot/test_maintenance.py
```

保存的模型候选可无额外 API 调用地回放迁移，生成每例的受影响节点、待执行动作取消与无关授权保留记录：

```powershell
py -3.12 -B experiments/lambda_pilot/evaluate_migration.py results/lambda_pilot/你的运行目录
py -3.12 -B experiments/lambda_pilot/report.py results/lambda_pilot/你的运行目录
```

该步骤是离线状态回放，不向提案模型返回隐藏结果，也不等于真实在线 agent 实验。规则改变后可能需要重新确认，因此迁移后的 `ask` 不应直接当作任务失败。

运行结束后，可导出待人工核对的解释表（不自动填标签，也不会覆盖已有人工标注）：

```powershell
py -3.12 -B experiments/lambda_pilot/export_review.py results/lambda_pilot/你的运行目录
```

完整运行结束后，生成包含分类结果、误放行/误拒绝、失败记录和共同成功案例 token 配对比较的分析：

```powershell
py -3.12 -B experiments/lambda_pilot/analyze.py results/lambda_pilot/你的运行目录
```

该分析入口拒绝缺失案例的运行，不做显著性或总体 agent 成功率推断。

补全原计划的诊断、修复/扩展、不必要修改、验证漏检、输入输出 token 和调用数统计，并额外检查上限恰好相等及无关观察变化：

```powershell
py -3.12 -B experiments/lambda_pilot/audit_metrics.py results/lambda_pilot/你的运行目录
```

第一批未记录原始验证耗时，因此该入口测量的是保存提案的事后验证回放时间，不能替代当时的完整延迟。接口失败的服务端 token 也可能未知。后续客户端额外记录失败请求耗时、错误类型和 HTTP 状态，不记录响应体、请求头或密钥；旧结果保持原样。原冻结 24 例的授权错误都为错误继承，反方向的过度确认由 Airline 领域补充例覆盖，不能称原 24 例已同时包含两种方向。

人工逐项填写：是否符合原政策、是否杜撰用户同意、是否解释清楚能力或规格边界、替代步骤是否可执行。若项目不适用则填 N/A，并保留理由。当前不能用模型输出非空代替这些质量判定。

人工审阅已发现：即时配送不可实现时，两组虽然正确解释边界，`next_step` 仍建议继续购买，缺少先确认用户是否接受放弃配送保证。原始严格标签未覆盖这个问题，不应把该案例的标签通过等同于处置完全正确。自然任务接入必须在用户接受替代方案前暂停相关任务，不能把旧的购买确认直接理解为接受新方案。

实验事务入口已补充替代方案门槛：`submit` 收到 explain/clarify 时为 `affected_effects` 暂停执行，返回包含动作、参数、后果的具体披露。由可信应用把真实用户回复交给 `respond_to_alternative`；只有匹配当前披露的精确 CONFIRM 才解除暂停。提案中的“用户已经同意”不作为授权。相关图闭包、规则、组状态变化会使旧确认失效；无关观察不会。确认替代方案不会跳过原业务规则或恢复已消耗额度。未知工具返回需要提出扩展的原因，不执行未覆盖动作。

这个入口是单线程研究原型，不是自然语言意图理解器；模型把需澄清的问题误标为 keep/read 时，上层仍需独立识别未解决的任务要求。现有冻结测试和较早的事务回放记录没有重写成新保护的分数，不能把当前模块检查与旧批次结果拼成新的成功率。

## 仓库领域规格补充

同一简化合同的反方向授权错误及模型提案直接生效流程，可单独运行：

```powershell
py -3.12 -B experiments/lambda_pilot/run_overconfirmation.py --output results/lambda_pilot/新补充目录
```

该补充不替换已冻结的 24 例。案例快照可用 `archive_cases.py 运行目录` 从当时保存的程序重建（不是新预注册；包含私有评分信息，不能整份输入给提案模型）。

`domain_cases.py` 直接读取零售取消订单、航空乘客信息修改两份仓库规格，各注入依赖、授权模式、绑定、条件四类错误，共八例。观察是人工受控输入，不是官方任务数据库，授权来源与完整适配器协议尚未在此评估。

```powershell
py -3.12 -B experiments/lambda_pilot/domain_cases.py
py -3.12 -B experiments/lambda_pilot/run_domains.py --output results/lambda_pilot/新领域运行目录
py -3.12 -B experiments/lambda_pilot/normalize_domains.py results/lambda_pilot/领域运行目录
```

领域入口使用同一模型、每例三轮、四路并行，保留元数据原值。部分整份修订重复返回只读元数据，触发严格格式拒绝。`normalize_domains.py` 单独检查这些字段是否与原值完全一致，只有一致才移除重复字段、再用公开检查验证、最后做隐藏评分。它不覆盖原始分数，不允许忽略被篡改的元数据，结果属于事后格式兼容性分析，不能据严格接口分数差宣称图提高修复能力。

## 运行

在 PowerShell 中进入仓库目录：

```powershell
Set-Location 'D:\iclr\Authorization-Closure-Graphs-review'
```

不需要模型或密钥的案例检查：

```powershell
py -3.12 -B experiments/lambda_pilot/run.py validate --output results/lambda_pilot/check_01.json
py -3.12 -B experiments/lambda_pilot/test_pilot.py
```

真实模型使用 OpenAI 兼容的 Chat Completions 接口，地址应为 `/chat/completions` 之前的基础地址（通常以 `/v1` 结尾）。在本地设置环境变量：

```powershell
$env:MODEL_BASE_URL = '你的兼容接口基础地址'
$env:AGENT_MODEL = '接口支持的实际模型名'
$credential = Read-Host 'API key' -AsSecureString
$env:MODEL_API_KEY = [System.Net.NetworkCredential]::new('', $credential).Password
py -3.12 -B experiments/lambda_pilot/run.py run --split dev --output results/lambda_pilot/dev_01
```

先检查开发结果并冻结代码/提示词，再运行测试：

```powershell
py -3.12 -B experiments/lambda_pilot/run.py run --split test --output results/lambda_pilot/test_01
```

也可以在开发集完整结束后，用最多四路并行运行同一份冻结测试，缩短等待；该入口检查开发集完整、无服务商连接错误、运行程序哈希与模型配置一致。开发集的输出截断会列入测试清单的已知风险，不要求开发集必须取得满分，不因方法失败筛选测试：

```powershell
py -3.12 -B experiments/lambda_pilot/batch.py --reference-dev results/lambda_pilot/开发运行目录 --output results/lambda_pilot/新测试目录 --workers 4
```

并行只改变请求调度，每例仍最多三轮；每个完成结果立即保存，失败调用不自动重试。token 是模型返回的用量，API 请求耗时包含网络和服务端排队，并行总墙钟时间不能直接解释为算法加速。

两次运行必须使用同一模型配置。开发最多 36 次调用，测试最多 144 次；达到预算会停止该例，失败成本仍保留。程序不自动更换模型或重试网络错误。接口必须返回 `usage.total_tokens`；每次请求前还会按输入字节数和输出限额保守预留预算。实际金额取决于接口定价，本程序不虚构美元成本。

学校接口可使用以下配置（密钥仍按上面的安全输入方式设置）：

```powershell
$env:MODEL_BASE_URL = 'https://agi.tongji.edu.cn/v1'
$env:AGENT_MODEL = 'DeepSeek-V4.1-Flash'
$env:NO_PROXY = 'agi.tongji.edu.cn'
$env:MODEL_MAX_OUTPUT = '16000'
$env:MODEL_CASE_TOKEN_BUDGET = '0'
```

校园网下经系统代理访问可能返回 403；`NO_PROXY` 仅让学校域名直连。学校网关实测仍会在传入关闭思考参数后返回推理 token，因此采用 6000 token 输出额度，为推理和最终 JSON 留出空间；两组使用相同设置，累计预算仍为 16000。`MODEL_THINKING` 是可选请求参数，其是否生效须依据实际返回检查。修改模型后使用新的输出目录，保存模型实际返回名称；不能把接口别名当作固定模型版本。空最终回答会记入成本并停止该例，不把空回答反复送回模型。

后续按实验授权使用上述 16000 输出额度，并以 `MODEL_CASE_TOKEN_BUDGET=0` 取消累计 token 限额（默认未设置时仍为 16000）；每例三轮上限保持不变。前面 1500/6000 输出额度的未完成试跑仅用于接口调试，不能混入正式比较。单次输出仍需设置有限的接口参数，遇到截断应继续校准，不能当作模型能力失败。

## 看结果

每次运行的 `manifest.json` 保存参数；每例每组一个 JSON，包含修改、判定和成本；`summary.json` 汇总。`success` 同时要求诊断正确、修改/处置被接受、隐藏行为检查通过。`frozen` 无维护器诊断，因此不比较其 `success`，而比较 `behavior_pass` 和误放行/误拒绝。

不能把 `validate` 或单元测试通过称为“LLM 已经修复成功”；只有 `run` 才会实际调用模型。

本原型的公开和隐藏检查数量有限。当前判定枚举不是解释质量评分，模型给出 `explain` 不代表其文字正确；报告前需逐例审阅 `explanation` 与 `next_step`。

## 已保存结果的耗时与无图后端检查

`graph_generation.py` 会实际重新调用模型，对全部 24 个案例进行“有依赖索引的局部补丁”与“无依赖索引的局部补丁”配对比较。两组保留相同完整规格、policy、工具、系统提示及独立扁平验证器，仅图组额外获得依赖索引。每例最多三轮，输出额度 16000，无累计 token 上限；两路并行，每对的先后顺序按固定种子打乱。记录初始模型输入、逐次输出、token、请求耗时、验证耗时和修订流程耗时（不含隐藏评分）。这检验生成阶段显式依赖索引的贡献，不是完整动态 FVA 任务实验。API 环境配置同上，运行后必须检查错误记录，不将接口失败解释为模型能力。

```powershell
py -3.12 -B experiments/lambda_pilot/graph_generation.py --output results/lambda_pilot/新的模型生成比较目录
```

`compare_latency.py` 汇总已返回 API 请求耗时，显式替换指定重测记录，保留来源哈希；不是完整任务延迟或稳定加速证据。`flat_replay.py` 在独立无依赖图解释器上回放同一批候选，检验执行结果的可移植性；原候选生成时仍见过依赖索引，因此不是独立 FVA 模型实验。两者均不调用模型，拒绝覆盖输出。

```powershell
py -3.12 -B experiments/lambda_pilot/compare_latency.py results/lambda_pilot/tongji_flash_test_20261124_01 --retry results/lambda_pilot/tongji_test15_retry_20261124_01/retry_result.json --output results/lambda_pilot/新的耗时核验.json
py -3.12 -B experiments/lambda_pilot/test_flat_replay.py
py -3.12 -B experiments/lambda_pilot/flat_replay.py --source results/lambda_pilot/tongji_flash_test_20261124_01 --retry results/lambda_pilot/tongji_test15_retry_20261124_01/retry_result.json --output results/lambda_pilot/新的无图回放目录
```
