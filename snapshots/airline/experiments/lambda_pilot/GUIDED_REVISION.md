# 通过来源查询和依赖追踪进行局部修订

实现入口是 `guided_revision.py`。本版保留原 ACG 的语义与核心源码，来源文字与规则均不新增为授权节点。尚未运行模型实验，当前验证为本地程序检查和预设模型回答的流程检查。

新增零售测试见 [RETAIL_REVISION_TESTS.md](RETAIL_REVISION_TESTS.md)：14 条受控修订/不修订用例、连续两次修订检查，以及显式 API 运行入口。领域规格中的授权范围与执行元数据会被原样保留，补丁仍只允许修改 derivations/effects。这些测试尚不等于自然任务 runner 集成。

后续已增加实际零售消息循环的可选维护入口，见 [TASK_INTEGRATION.md](TASK_INTEGRATION.md)。接入代码和本地连接检查已完成；原 Tau 环境/数据尚缺，未完成真实 benchmark 运行验证。

## 三类记录

- ACG：复用现有 bindings、parents、rules_by_output、reverse_dependencies、版本及 evidence_ids。
- Λ：保留原 derivations/effects，派生规则使用 `rule:ID` 定位，动作条件使用 `policy:EFFECT:ID`，动作规格使用 `effect:NAME`。这些编号是查询引用，不是新的图节点。
- 来源：独立 `sources` 字典保存原文及版本；`links` 保存规则引用到来源 ID 的对应关系。来源链接不传播授权。来源语义是否支持规则必须另行审核。

## 查询与循环

`GuidedRevision.query(tool, target)` 提供三个只读工具：

| tool | target | 返回 |
| --- | --- | --- |
| sources | 来源 ID、规则引用、或 `*` | 原文、版本、对应规则、尚未关联的规则 |
| upstream | 原子名、规则/条件/动作引用、或 `*` | 上游路径、节点值/版本/父版本/证据、规则及来源 |
| downstream | 原子名、规则/条件/动作引用、或 `*` | 下游计算、涉及的参数绑定、批准、条件与动作规格 |

图中尚未出现的值标记为未实例化；不存在的目标明确报告缺覆盖，提示查看来源，不把查不到当成无关。派生依赖复用 ACG 索引；动作条件和使用位置从 Λ 提取，只作为查询结果。旧图遗漏的边仍须通过来源比较发现。

`run(issue, model, max_turns=12)` 接收变化说明或公开验证失败。模型可一次批量查询，也可多轮选择不同路径或查看完整来源。修订前要求完成来源、上游和下游查询，但不限制具体搜索目标。模型随后返回局部补丁及 source_links；程序检查引用、审核来源对应关系、验证候选，然后在副本中迁移状态，全部通过才发布新引擎和来源关联。验证失败及其定位信息返回模型，原候选不生效，后续补丁仍基于原规格。模型调用失败或轮数耗尽返回未完成，原状态不变。

## 来源建立与更新

已有 Λ 可以用 `propose_source_links(spec, sources, model, review_sources)` 提出关联。它要求报告未能对应的规则，不把关联存在视为语义正确。回填审核需要判断“该规则原本应实现哪条要求”，即使现有规则有错误也应允许正确的来源关联。只有 `accepted=True` 且没有 unresolved 时才应使用其关联。也可直接输入已经核对的关联。

`update_source(source_id, record, expected_revision=...)` 是可信应用入口，模型查询工具无法调用。它保存旧新来源版本、返回相关规则，并使旧修订提案过期；它本身不修改 Λ 或创建授权。新增来源也从此入口进入。应用应在已知规则需要维护期间使用现有执行暂停机制，不能继续把旧规格当作已满足新要求。

## 验证接口

构造 GuidedRevision 必须提供两个回调，没有默认“自动通过”：

- `review_sources(candidate, links, sources)` 返回 `{accepted: bool, findings: [...]}`，负责检查来源与规则是否相符。可用 `model_source_reviewer(model)` 构建模型审核，也可接人工或其他审核器；模型审核不是形式证明。
- `validator(candidate, proposal)` 返回 `{accepted: bool, findings: [...]}`，负责政策及行为验证。失败项应包含 `location`、`expected`、`actual`、`counterexample` 和相关条件。实际验证力度取决于调用者提供的检查。

`purchase_validator(public_samples)` 是现有购买案例的可运行示例，提供动作位置、预期/实际判定、原因、反例、条件表达式及实际输入值。它还列出候选规则供进一步查询，不能将这份列表称为已经证明的根因集合。其他领域需提供对应验证器。隐藏评分用例不能传入这个会向模型反馈的回调。

确认与来源审核分开：审核通过不代表用户确认，迁移调用已有 `migration.migrate` 使相关绑定失效并保留执行额度。后续真实执行仍经现有可信确认与执行入口，本模块自身不派发业务工具调用。

## 接入示例

```python
from guided_revision import GuidedRevision, api_model, model_source_reviewer, purchase_validator

# engine 是已建立当前授权/证据的 ACG 引擎。
# sources = {"cost": {"text": "...原文...", "version": 1}, ...}
# links = {"rule:compute_total": ["cost"], ...}，由审核后的关联提供。
maintenance = GuidedRevision(
    engine, sources, links,
    validator=purchase_validator(public_samples),
    review_sources=model_source_reviewer(api_model),
)
# 以下调用才会真正访问模型；本次未执行：
# outcome = maintenance.run({"changed_source": "cost", "description": "..."}, api_model)
# outcome 包含结果和完整查询/反馈记录；api_model.calls 保存实际调用用量和耗时。
```

模型接口沿用现有 MODEL_BASE_URL / MODEL_API_KEY / AGENT_MODEL 配置，`api_model` 是显式调用适配器。实验模型、预算、案例、基线和统计方案待另行确定，本版不将默认轮数当成实验设计。

本地检查：

```powershell
py -3.12 -B experiments/lambda_pilot/test_guided_revision.py
```

覆盖旧图漏边时读取来源、上游证据与下游使用位置、未实例化规则、完整查询、来源引用拒绝、审核/验证失败不生效、反馈后再次修订、新工具扩展、来源版本更新、迁移与旧提案拒绝，以及模型调用失败。预设回答只检查流程，不证明 LLM 已具备这些能力。

## API 恢复处理

修订与审核统一使用 reliable_model.RecordedModel：每次逻辑调用最多 4 次请求；临时网络错误、408/429 和指定 5xx 退避重试，401/400 不盲重试；length/max_tokens 视为截断，即使 JSON 可解析也不接受，输出额度默认从 16000 提高到最多 32000；空回答、无效 JSON 或非对象 JSON 返回格式反馈后重试。额度可通过 MODEL_MAX_OUTPUT / MODEL_MAX_OUTPUT_CEILING 配置，须符合实际模型限制。每次尝试单独记录 token、耗时和失败类型，未知用量不伪造为零。重试耗尽则不发布修订。完整 JSON 内的补丁/验证错误继续由既有修订循环反馈。

验证：56 项本地检查通过；学校 DeepSeek-V4.1-Flash 真实 JSON 请求成功，82 token、接口约 0.53 秒。该单次请求仅确认连通和正常输出；故障恢复通过模拟超时/限流/截断/格式错误验证，不代表已经完成大规模稳定性实验。
