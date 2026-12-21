# GRScenes Interaction Benchmark v1

[在 v1 上运行 Genie02 纯导航](g2_navigation/RUN_V1.md) · [启动脚本](g2_navigation/run_v1.py)

## 多物体运行包

服务器目录为 `/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220`。包含 10 个场景、100 个任务和 `index.html`、`FINAL_VALIDATION.json` 等文件。每个场景的 T09、T10 可用于纯导航，其余 80 个交互任务需要额外的交互策略。

- 静态环境等比放大至 1.20 倍，Genie02 与可交互物体保持原尺寸。
- S02 和 S07 采用分散后的障碍物布局。S07-T02、T03、T04、T06 调整过起点或终点。
- 起点朝向参考通道的空闲方向，终点按局部停车空间筛选。导航器运行时不使用参考路线。

## 验证范围

运行包中的 `FINAL_VALIDATION.json` 记录端点验证情况。S07-T04 最后一次调整后的起点已做静态净空检查，该文件未提供新起点的完整 PhysX 复测结果。端点验证与端到端导航成功率分开统计。

离线评估使用[重新冻结的 v1 清单](g2_navigation/v1-evaluation-manifest.json)。运行包自带清单的场景标识和数据划分差异见[运行说明第 5 节](g2_navigation/RUN_V1.md)。
