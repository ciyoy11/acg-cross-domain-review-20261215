# Linux 阅读和运行

## 先离线

使用 Python 3.12。根 README 的安装和 tools/run_offline.py 不需要 GPU。三个域分别运行，防止导入不同快照的同名 acg 模块。安装 vendor/tau2 的过程会下载依赖；真正模型请求只在显式 --execute 后发生。

本地快照包含实际 Tau2 2.0.0 源码，保留源码比只装任意最新 tau2 更适合核查。包含本地对应的公开合成数据库；也可以从 Tau2 官方项目 https://github.com/sierra-research/tau2-bench 获取对应数据，按 snapshots/*/configs 中的哈希核验。若与 frozen hash 不符，应调查版本差异，不能改哈希使检查通过。不要把主模型尚未读取的数据库内容送入观察缓存。

## Tau 在线诊断

```bash
read -rsp 'Tongji API Key: ' MODEL_API_KEY; echo
export MODEL_API_KEY
python tools/run_tau.py airline --data /absolute/path/to/tau2/data \
  --tasks 18 --output /absolute/path/to/new-output --execute
unset MODEL_API_KEY
```

Retail 将 airline 改为 retail，使用 Retail 对应题号。脚本保留当前快照的模型、预算、评分与规则。它是服务器直接入口，不提供生产级断点队列；不要把本地 Windows 专用续跑器当成 Linux 程序。首次启动前检查源码模型配置和服务可达性。没有可用 API 密钥时只做离线检查，不编造在线结果。

先前请求捕获工具仍存放在 diagnostics/historical_windows。它们按原路径保留供审查；重放时需要将路径参数化，并从真实 runner 截获请求，包括运行时采样 persona 和 seed。只读重放不应执行返回的工具调用。

## AppWorld

需要准备上游 AppWorld 及 InterventionBench 环境、应用数据库与任务数据；API 源码与工具清单不等于完整沙箱。遵循各上游版本的安装文档，参考 stage1/requirements.freeze.txt 和源码 import。此包没有声称新的 Linux 全量安装已验证。

```bash
export ACG_REPO_SRC="$PWD/snapshots/appworld/src"
export ACG_STAGE1_ROOT="$PWD/snapshots/InterventionBench-stage01-20261203"
export ACG_STAGE2_ROOT="$PWD/snapshots/InterventionBench-stage02"
export APPWORLD_ROOT=/absolute/path/to/prepared/appworld
export PYTHONPATH="$ACG_REPO_SRC:$PWD/snapshots/appworld/experiments/lambda_pilot:$ACG_STAGE2_ROOT:$ACG_STAGE1_ROOT:$ACG_STAGE1_ROOT/third_party/InterventionBench/src"
python snapshots/appworld/scripts/run_appworld_unified.py \
  --tasks "$ACG_STAGE1_ROOT/pilot_20_tasks.json" --indices 0 \
  --methods raw unified --output /absolute/path/to/new-world-output
```

上面是默认无付费调用的预检；预检通过后才考虑加 --execute。`pilot_20_tasks.json` 是早期小规模环境检查清单，不是官方全量，也不是平衡 300 题正式子集。部署基线的选题/队列实现位于 appworld-baseline；请检查它们各自的数据入口。

stage1/evaluate_official.py 会调用打包的第三方评分脚本；它不是安全审计器。代码已记录 historical_evaluator_identity_verified 等边界，不能从名字 official_success 推断与缺失历史脚本完全等价。

## 资源

当前模型走远程 API。此仓库没有启动 vLLM 或 GPU 服务的步骤；不要在共享服务器运行 pkill vllm、杀其他用户进程或清 GPU。
