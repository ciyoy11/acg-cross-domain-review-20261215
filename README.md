# ACG：供 Claude 审查的研究代码快照

此仓库用于检查正在开发的 Authorization Closure Graphs（ACG）、Λ 维护，以及 Retail、Airline、AppWorld 接入。快照日期：2026-12-15。它不是经过全域验收的正式发行版。

**先读 [给 Claude 的审查说明](docs/CLAUDE_REVIEW.md)，再读 [核心故事与方法原稿](docs/ACG_核心故事与方法定稿_20261214.md)。** 原稿按用户指定原样保留；其中的方法主张、文献概括和期望不自动代表代码已实现、实验已证明或文献已逐条复核。

## 我们在做什么

研究目标是在动态多步骤任务中兼顾任务完成与操作安全。模型理解意图、识别对象和澄清；程序复用领域规格、已观察事实与依赖关系，管理持续有效的批准、分析相关动作的顺序、选择共享补查，并在变化后修复受影响部分。Λ 维护在政策和工具契约约束下生成、审核、热安装规格，不能以通过任务为理由降低政策或绕过用户确认。

任务成功率和安全指标是主线，Token、查询、确认和重算成本是补充。请不要按历史参考答案反向修改政策，也不要通过漏登记目标、拆单或删依赖强行解除规划暂缓。

## 文件布局

| 路径 | 实际来源与用途 |
| --- | --- |
| `snapshots/retail/` | `ACG-retail-p0-20261213`，Retail 正式 P0 批次代码 |
| `snapshots/airline/` | `ACG-airline-repair-v5-20261215`，今天的 Airline v5；不是之前 v4 全量结果对应代码 |
| `snapshots/appworld/` | `ACG-unified-20261209` 中的共享引擎、Λ 与 AppWorld 合体入口 |
| `snapshots/InterventionBench-stage02/` | 当前 AppWorld 任务控制、批准、规划和 Λ 适配层 |
| `snapshots/InterventionBench-stage01-20261203/` | AppWorld 客户端、评分桥接及必要上游源文件 |
| `snapshots/appworld-baseline/` | 已部署的 Raw／AgentSpec 批次适配，和合体方法分别保留 |
| `vendor/tau2/` | 本地实际安装的 Tau2 2.0.0 文本运行时源码、公开任务与政策；包含公开合成数据库，不含运行轨迹 |
| `diagnostics/` | 当前失败的脱敏证据摘要和捕获脚本；历史脚本仍带 Windows 路径 |
| `SOURCE_MANIFEST.json` | 每个源文件的来源及本次快照 SHA-256 |

**不要把多个 `src/acg` 同时放入 PYTHONPATH。** 三域快照可能有差异。先审查原部署，再提出如何统一。`snapshots/appworld-baseline/AGENTSPEC_PORT.md` 明确描述适配边界；不能把本地 `action_inspection` 或单次确认检查直接当作完整上游 AgentSpec DSL。

## Linux 上如何使用

无需 GPU 或 vLLM；当前配置请求远程 OpenAI 兼容 API。Python 3.12，建议每域独立环境。先做纯离线检查：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ./vendor/tau2
pip install pytest jsonschema requests
python tools/check_snapshot.py
python tools/run_offline.py airline
```

`run_offline.py` 在独立子进程中设置当前快照、Tau 数据和 AppWorld 源码路径，测试期间移除模型密钥。测试不是在线模型成绩，也不证明所有逻辑正确。

本仓库包含 Tau 公开合成数据库；不含 AppWorld 大型沙箱、应用数据库、第三方模型服务密钥、审核缓存或正式结果。Tau 数据与各快照的哈希配置仍需核对；运行中不允许用隐藏数据库补全模型尚未观察的事实。AppWorld 请按上游说明准备完整环境，见 [运行说明](docs/RUNNING.md)。

公开源码中保留原有本机路径以便追踪。Linux 执行使用 `tools/run_tau.py`，不使用 `run_*_resumable.py`：后者依赖 Windows `ctypes.WinDLL` 文件锁。不要直接照抄历史 Windows 命令。

## 当前首先要审查的问题

- Airline 模拟用户首轮出现纯推理截断空正文，主模型曾反复索要已提供的 user ID。
- 原探针漏了正式运行采样出的 persona 和 seed，探针成功不足以证明正式任务恢复。
- 空回复重试耗尽后错误进入 UserMessage 构造，并被末尾模型校验错误覆盖。
- v5 修改的写后失效、航班补查剪枝、就绪策略与确认状态交接仍需在线验收。
- Retail 多动作交接偏晚，模型可能先做完可由程序共享的读取；不要为了固定流程破坏对象识别与任务完成。
- AppWorld 创建型接口的未知影响、共享读依赖和重提交保留语义需要审查；基线排队、额度故障与评分身份也需单独核对。

详细事实、未证实假说、建议审查顺序见 [CURRENT_ISSUES.md](docs/CURRENT_ISSUES.md)。不要把“暂时接口故障”“所有代码无问题”或“必能提高成功率”作为既定结论。

## 公开范围

未包含 API 密钥、SSH 凭据、真实对话日志、运行结果、用户登录凭证或内部推理正文。少量测试中的疑似密钥字面量已替换成占位符，见打包说明。上游源文件保留原声明，本仓库未替原作者重新授权；见 [THIRD_PARTY.md](THIRD_PARTY.md)。
