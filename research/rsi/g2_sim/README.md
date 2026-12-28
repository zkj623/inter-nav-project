# Genie02 仿真实验

本目录从单个物体的抓取验证，逐步扩展到多视角规划、固定底盘视觉对位和整机交互导航。先看 [整机演示流程与快速核验](closed_loop/README.md)，或按问题进入对应目录。

| 模块 | 研究内容 | 结果的统计单位 |
| --- | --- | --- |
| [closed_loop](closed_loop/README.md) | 观测通路、试推或试提、选择动作、清障后重新导航 | 在线整机回合、配对物理回放和离线测量分开报告 |
| [interaction_study](interaction_study/README.md) | 抓前对位、ACT 跨场景视觉输入、双腕与间距修正 | 固定底盘的局部抓取摆位 |
| [task_planning](task_planning/README.md) | 实例跟踪、平面姿态估计、移动顺序与放置点搜索、双臂空间筛查 | 规划任务与早期移动仿真分开统计 |
| [iterations/20261118](iterations/20261118/README.md) | 刚体抓取时间步修正与新增物体 | 同初始状态的重复抓取 |
| [刚体抓取快照](RIGID_GRASPS.md) | 原始 Genie Sim 机器人模型接入、15 种物体、完整抓取判据 | 按物体及候选编号统计重复试验 |

场景定义在 [Basket V1-test](../../benchmarks/interactive_nav_v02/BASKET_V1_TEST.md)。[Phase 2 移动基线](../../benchmarks/interactive_nav_v02/g2_navigation/phase2/README.md) 保留了使用预设动作的 S01 路线。

## 分别核验

在仓库根目录使用 Python 3.10 以上运行。以下命令使用标准库，无需显卡或 Isaac Sim。

```bash
python3 -B -S -m research.rsi.g2_sim.closed_loop verify
python3 -B -S research/rsi/g2_sim/interaction_study/verify.py
python3 -B -S research/rsi/g2_sim/verify_snapshot.py
```

第二条命令也核对上层规划与固定底盘实验之间的任务编号、场景和运行记录。第三条检查早期刚体抓取，不涉及整机策略。

## 维护约定

- 新的整机交互实现、测量和测试位于 [closed_loop](closed_loop/README.md)。新增结果需要单列来源、条件与判据，保留失败和未启动项。
- `snapshot/`、`fixtures/`、`results/`、`baselines.json` 和 `snapshot_manifest.json` 对应早期冻结证据。历史目录按原路径保存，避免破坏源码指纹和复现命令。
- `workspace.py` 只服务于[早期刚体抓取](RIGID_GRASPS.md)。整机任务使用[自己的运行入口](closed_loop/REPRODUCE.md)。外部机器人模型、USD、场景与权重由有权限的工作区提供，来源见 [upstream.json](upstream.json)。
