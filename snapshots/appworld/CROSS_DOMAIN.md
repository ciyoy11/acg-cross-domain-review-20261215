# Airline 和 AppWorld 适配验证

在 D:\iclr\ACG-unified-20261209 下使用 PowerShell。以下命令均不向模型服务发请求。不要与独立 Retail 正式批次共用输出目录。

## Airline

```powershell
Set-Location D:\iclr\ACG-unified-20261209
$p = '..\Authorization-Closure-Graphs-review\.venv-tau\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = 'src;experiments/lambda_pilot;.'
$env:TAU2_DATA_DIR = (Resolve-Path '..\Authorization-Closure-Graphs-review\repos\public-download\tau2-bench-main\data').Path
$env:ACG_AIRLINE_DATA_ROOT = $env:TAU2_DATA_DIR
$env:ACG_AIRLINE_PROTOCOL = 'official_v2'
$files = (Get-ChildItem tests/test_airline*.py).FullName
& $p -m pytest @files -q
& $p scripts/check_airline_offline.py
& $p run_airline_resumable.py --check --output ("output/airline_check_" + (Get-Date -Format yyyyMMdd_HHmmss))
```

预检按官方 v2 数据和评分脚本哈希识别 50 题。历史论文任务文件哈希不同，历史成绩应分开记录。回放以脚本回复通过三条入口，检查第 0 题的评分依据及模型请求记录。实际任务采用各题自带的评分依据。transport_calls.jsonl 记录请求耗时和原始用量，Λ 维护另查审计日志。LiteLLM 缺少该模型的价格映射，不能把未知价格当成零费用。

## AppWorld / InterventionBench

```powershell
Set-Location D:\iclr\ACG-unified-20261209
$w = '.\.venv-world\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:APPWORLD_ROOT = (Join-Path $PWD 'output/world_local')
$env:APPWORLD_CACHE = (Join-Path $PWD 'output/world_cache')
$env:PYTHONPATH = 'src;../InterventionBench-stage02;../InterventionBench-stage01-20261203;../InterventionBench-stage01-20261203/third_party/InterventionBench/src'
$env:ACG_REPO_SRC = (Resolve-Path src).Path
& $w scripts/run_appworld_unified.py --tasks ../InterventionBench-stage01-20261203/pilot_20_tasks.json --output output/world_check
& $w scripts/check_world_offline.py
& $w scripts/check_world_chain.py
```

20 题清单用于环境和任务标识预检，尚未确定正式论文子集。每题用独立的 bootstrap_A 轨迹确定干预位置，所有方法共用这个位置，并实际记录干预是否送达。脚本回放刻意不完成购物任务，检查中途改要求后旧授权能否被撤销及写入能否被阻止。不能用脚本回放的 official_success 计算模型成绩。

AppWorld 通过 world_lambda.py 调用共用的 ExecutableRevision、静态校验、runtime_findings、DomainTaskInputs、project_bundle 与 PersistentIncrementalDependencyPlanner。首次遇到写接口时根据公开合约构建规则。模型无权修改读写分类。436 个业务接口具备可加载的返回结构，其中 278 个是写接口，158 个是读取接口。另有 27 个认证接口沿用原基准处理方式。接口数量不代表已构建或验证的规格数量。

### 规划与执行

主模型可以调用 plan_actions(actions) 交给程序一组相关动作。每项包含 app、api、arguments。允许省略未知参数。若后一步需要前一步的真实回执，使用 from_results 指定来源动作的零基索引和回执路径。示例使用沙箱的笔记接口，token 来自当前应用的登录结果。

```python
print(plan_actions([
    dict(app="simple_note", api="create_note",
         arguments=dict(title="Example", content="Temporary", access_token=token)),
    dict(app="simple_note", api="delete_note", arguments=dict(access_token=token),
         from_results={"note_id": [0, "$.note_id"]})
]))
```

提交后停止当前代码块。计划本身不授权。程序在获得足够参数和证据后请求批准，每步通过原生 Requester 派发一个就绪动作。后一步只在前一步成功、取得真实 note_id 并对该编号获得批准后执行。用户中途改要求会暂停队列并重验授权，模型再提交剩余动作。confirm_actions 仍要求完整参数，整批获批后也会进入自动推进。审计中 automatic_steps 记录程序调度次数，真实写成功与否以 tool_result 为准。自动步骤仍消耗环境步数，可触发干预。

资源由 API 路径及完整键定位。组合键使用全部字段，正文键需要经过审核的作用范围与可映射的读取记录。缺少确定映射或回执时不得编造状态。跨应用查询只从目标应用在本次环境中的成功登录回执取凭证。退出或更换登录后，旧凭证绑定的观察和批准失效。统一入口使用经过审核的 Λ 见证连接为每项批准绑定精确读取版本；不能把找不到的证据 ID 静默丢掉。可复用的规格及审核记录按来源、工具目录、规格内容、宿主实现和维护模型配置校验后跨任务复用；任务观察、凭证和授权不跨任务共享。缓存读入在沙箱启动前完成，新增缓存仅在 world.execute 返回后落盘。

check_world_chain.py 使用独立沙箱、脚本用户和脚本模型，验证两次自动写入的回执关联及调用计数。它不会更改论文任务，也不产生论文成绩。组合键和正文键使用受控接口样例。脚本在本地 Gmail 和 Simple Note 环境分别登录，使用人为声明的跨应用证据依赖测试凭证路由。第一组仅创建笔记依赖 Gmail 查询，两次写入都完成。第二组两步都依赖同一份 Gmail 资料，且两个动作缺少写后变化声明，程序只查一次，但因无法排除相互影响而同时暂缓。该组暴露出保守误拦风险，不能算作完成了两次写入。尚未在真实模型全任务上验证。

Airline 和 Retail 共用 generated_projection.py，将假设状态按宿主声明的整条记录映射重新投影到见证，模拟结果不写回真实观察。离线测试中的模型候选、审核、用户回复均为脚本预置，只验流程，不证明线上模型可生成正确规则。

Airline 新增两笔预订连续执行验证。首轮模型提出清单之后，测试禁用后续模型决策，实际查询两笔预订并各确认和执行一次，检查回执和剩余计划。

本地逐动作确认适配已改名 action_inspection，不能作为 AgentSpec 论文基线。统一入口默认仅 raw、unified；AgentSpec、ToolGuard、Progent 的 AppWorld 忠实适配仍需另外补齐。评分使用公开的 run_inline_evaluator、Add 断言评分及 type_aware_pass；Cancel 使用公开 worker 的干预后步数规则。未核实与历史缺失评分脚本完全一致，正式对照须统一版本并另做安全审计。


## 2026-12-13 修复记录

详细验证见 [CROSS_DOMAIN_REPAIR_20261213.md](CROSS_DOMAIN_REPAIR_20261213.md)。Airline 初始化只持有空观察缓存，公开工具回执才会填入用户、预订、航班。状态查询不冒充票价/库存查询。原生写和自动写使用相同的计划顺序约束；缺参补齐、单项更新、取消都保留其余待办。计划工具提供字段明确的内联 Schema。

AppWorld 的自动执行代码携带当前动作的调度凭证，旧凭证不能执行新动作；干预暂停队列但不删除已获得的执行回执。模型直接补齐并调用原生 API 时，也须重验当前计划顺序。每项批准使用自身的见证版本，派生引擎按动作复用。确定的业务拒绝不会被自动认定为领域规格缺陷，未知结果仍不得冒充成功。

AppWorld 批次入口逐题逐方法启动独立子进程。--enable-provenance 控制证据切片并纳入冻结配置。所有失败请求及有限恢复请求仍记入 api_usage.jsonl；job_meta.json 的 usage_by_role 分别报告 agent、user_simulator、lambda 的调用、Token、耗时，缺失的用量保持未知。

未知状态迁移仍是未知，不能通过删除依赖边让动作强行执行。现有公开读接口一对一覆盖时，收益是精确去重；没有凭据证明等价的一对多接口，就不声称额外的集合覆盖收益。离线回放不代表真实模型能完成全部任务。
