# 打包验证

2026-12-15，本地 Python 3.12 环境验证，未发起模型请求：

- 源文件 SHA-256、Python AST 和密钥模式扫描通过；以 SOURCE_MANIFEST.json 为完整清单。
- Airline 选定的计划事务、提供方协议和 v5 交接测试：23 passed。
- Retail 两组 oneshot 流程测试：22 passed。
- AppWorld 创建影响和计划事务测试：15 passed。

这些是快照能否用于审查的局部测试，不是完整离线门禁，更不是三域在线通过率或 Linux 全新部署验收。

Retail 实验目录原本遗漏 `test_tau_retail_graph_controller.py` 测试辅助模块，本次从合体目录补入该文件以运行已有测试，来源在 manifest 中单独记录。运行时代码没有因此修改。

未公开实验日志与完整轨迹。当前故障证据采用 CURRENT_ISSUES.md 的脱敏摘要；其中线上观测与待验证假说分开陈述。原方法文档原样保留。
