# Genie02 室内清障与继续导航

[返回 Genie02 目录](../README.md) · [结果与失败](RESULTS.md) · [如何复现](REPRODUCE.md) · [如何读代码](ARCHITECTURE.md) · [数据字典](RECORDS.md)

**篮子挡住了去路，机器人该怎么办？** 它会先确认能否绕开。如果没有通路，就靠近篮把，抓稳后试推或试提。篮子能贴地跟随就沿地面移开，适合搬运就提起移开。两种尝试都没有可靠证据时，松手停止。成功清障后重新观测、规划并驶向原目标。

这个目录包含面向 Genie02 的双臂整机控制代码、归档实验的精简记录和离线核验程序。实验环境为 Isaac Sim 4.2 中的四个已知室内场景，物体为同款直立编织篮。

## 快速核验

从**仓库根目录**运行。前两条 Python 命令只使用标准库。第三条需要 NumPy。均可离线执行。

```bash
M=research.rsi.g2_sim.closed_loop
python3 -B -S -m "$M" summary
python3 -B -S -m "$M" verify
python3 -B -m "$M" replay
```

- `summary` 从表格汇总四个房间的动作、终点偏差和配对结果。
- `verify` 核对 37 份数据文件、331 次启动、124 个程序版本的索引、184 个决策步骤和留一房间划分。
- `replay` 从保存的距离、接触和腕部测量重算 8 组动作及试探顺序，另核对 15 个腕部校正输入与方法组合。此项使用已存试提模型分数。
- 在受信任的实验室工作区，还能[复核原始记录、深度定位与 ACT 推理](REPRODUCE.md)。显式选择 `simulate` 才会启动 Isaac Sim。

## 结果摘要

| 问题 | 实验条件 | 观察结果 |
| --- | --- | --- |
| 能否识别、试探、移动障碍并到达原终点 | 四个房间原始摆位各一次，在线头部及双腕 RGB | 4/4 通过任务及附加接触复核，85 次 ACT 查询，平均停车误差 5.28 mm |
| 同一房间能否根据约束改变动作 | S04 自由、限高、固定、有侧路 | 分别搬运、贴地移开、松手停止、直接绕行 |
| 先试再选是否省时 | 几何控制器，四对直接搬运与主动试探 | 均为 4/4 通过，平均仿真时间减少 9.07% |
| 改善来自控制还是腕部校正 | 8 个摆位固定接近记录，2 × 2 交叉对照 | 早期控制 5/8 和 6/8，整合控制 7/8 和 8/8 |

**如何理解 8/8**　交叉对照复用了接触前的 ACT 指令和腕部测量，后续物理和决策重新执行。在线视觉主结果是原始摆位 4/4。另一个[固定底盘的 8/8](../interaction_study/wrist/README.md)只评价局部抓取。所有房间都参与过开发，不能据此估计未知房间成功率。

## 代码与实验的对应关系

| 目录 | 主要入口 | 用途 |
| --- | --- | --- |
| [simulation](simulation/) | [workflow.py](simulation/workflow.py) · [session.py](simulation/session.py) | 一次整机回合的阶段、执行与资源检查 |
| [sensing](sensing/) | [near_view.py](sensing/near_view.py) · [terminal_eyes.py](sensing/terminal_eyes.py) | 深度定位、头部和双腕图像、ACT 交接 |
| [policy](policy/) | [decision.py](policy/decision.py) · [probe_order.py](policy/probe_order.py) | 试探顺序、推搬切换与停止 |
| [control](control/) | [terminal.py](control/terminal.py) · [pressure_stop.py](control/pressure_stop.py) | 末端对准、接触监测和制动 |
| [planning](planning/) | [nav_world.py](planning/nav_world.py) · [stage_adapter.py](planning/stage_adapter.py) | 检查通路、清障后重新规划 |
| [evaluation](evaluation/) | [verify.py](evaluation/verify.py) · [replay.py](evaluation/replay.py) | 数据一致性、动作复算和配对检查 |
| [records](records/) · [tests](tests/) | [数据字典](RECORDS.md) · [测试命令](REPRODUCE.md) | 发布的测量、标签、结果和回归测试 |

整机入口以 **v110** 为基础重组。它继承 v109 的在线主流程，并支持正负 8 mm 摆位。另提供末端定位对照和独立诊断模块。表格中的成绩来自[当时实际执行的版本](records/versions.csv)。本次整理保留了原始记录的指纹，未用模块化后的入口重新做物理仿真。

## 适用范围

- 主流程使用已知静态地图、篮子模型、预选站位、仿真定位、简化深度、接触和姿态保护。支持的任务为 `S01-T08`、`S03-T06`、`S04-T07` 和 `S05-T03`。
- 双臂主流程提高了仿真躯干的力矩上限并使用模拟工作灯。清障位置由规划器选择，未采用官方固定停放评分。没有真机运行或实机控制入口。
- 本仓库发布可独立复核的记录和主要实现。完整仿真依赖授权的工作区、外部模型、权重和运行环境。原始图像、USD、轨迹和历史版本快照保留在实验室数据盘。
