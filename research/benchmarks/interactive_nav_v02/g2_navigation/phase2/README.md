# Phase 2 · Genie02 仿真联调存档

本分支保存 2026-12-21 在 [编织篮 v1-test 基线](https://github.com/zkj623/inter-nav-project/commit/208f92aa432907ab32cd76f78c6e613d5dbe96f4) 上完成的两次试跑。代码基于 [Phase 1 四足导航](https://github.com/zkj623/inter-nav-project/tree/phase1-quadruped-v-final) 的 Voronoi 规划器，固定提交为 `aad62d7476583abeb75ea9404bcc4ca9d85a0806`。下载 [S01 离线回放](evidence/S01-results.html) 后用浏览器打开。

| 任务 | 实际过程 | 终点距离 | 底盘路径 | 仿真时长 |
| --- | --- | ---: | ---: | ---: |
| S01-T10 | 纯导航，11 项审计通过 | 0.476 m | 5.161 m | 67.9 s |
| S01-T08 | 指定 O03 并用脚本搬移，在线导航到达，存在碰撞 | 0.476 m | 6.674 m | 157.9 s |

**S01-T08 只验证已知物体位姿下的分阶段物理流程。** 起点、篮子、目标来自 S01。轮关节驱动底盘，双臂用 IK、理想化躯干驱动与重力补偿。抓取位置、接近与搬移路线由脚本指定，篮子没有绑定机器人。提起后持续保持 3 秒，期间最小抬升约 0.182 m。篮子水平移位约 1.44 m 后落地。退回通道再从空地图启动在线 Voronoi 导航。抬升时 O03 接触底盘，收臂时左臂碰到墙和鞋柜，详见[接触记录](evidence/S01-T08/trial1/contact-summary.json)。评估器的成功标志只表示通过到达停车检查，不能据此宣称自主交互或全程无碰撞。

## 核验原始记录

在本分支仓库根目录运行下列命令。只读核验使用 Python 标准库，无需模型和 GPU。

```bash
cd research/benchmarks/interactive_nav_v02/g2_navigation/phase2
python3 run_s01.py --verify
```

[原始脚本](snapshot/)和[实测记录](evidence/)由 [SHA-256 清单](snapshot.json)校验。两项试验均按 v1-test 的冻结 manifest 重新计算 10 Hz 路径和末 10 个样点的停车条件。T08 的 t=0 位姿取自 `interact.log` 中的 BEFORE 实测行，其余样点取自轨迹。存档仅含必要日志行与接触摘要，完整现场文件保留在服务器 `/data20t/embodied/zkj/v1-basket-trial-20261221-2005`。

## 在服务器复跑

```bash
cd /data20t/embodied/zkj/phase2-genie2-sim-v1-20261221/research/benchmarks/interactive_nav_v02/g2_navigation/phase2
PY=/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python
"$PY" run_s01.py --check
"$PY" -u run_s01.py --gpu 2 --out "$HOME/phase2-trials/$(date +%Y%m%d-%H%M%S)"
```

`--check` 额外检查服务器上的 S01 输入、模型、动力学辅助代码及 Phase 1 规划器依赖。模型、底层场景和 Isaac Sim 4.2 环境沿用[基准说明](../../BASKET_V1_TEST.md)中的目录，可用 `--runtime`、`--model`、`--rsi` 修改。模型目录需含 [model_support](model_support/) 中的两个辅助模块及上级目录的 `g2_kinematics.py`。若重新检出规划器，请从本仓库的 `phase1-quadruped-v-final` 分支检出上述固定提交并保留原始换行。

[run_s01.py](run_s01.py) 是存档时新增的入口。现场试跑分别用 GPU 0 和 2，入口改为在指定的单张卡上顺序执行，允许 0–4。先运行 [T10 纯导航](../run_v1_test.py)，再为 T08 准备独立场景，并在同一物理仿真会话中依次执行下列脚本。

1. [boot.py](snapshot/boot.py) 加载机器人、物理层与重力补偿。
2. [trial1.py](snapshot/trial1.py) 从真实任务起点行驶至 O03 前方。
3. [grasp1.py](snapshot/grasp1.py) 伸臂、下探、闭合、提起并保持。
4. [carry1.py](snapshot/carry1.py) 带载后退、转向、前移、放下与收臂。
5. [depart1.py](snapshot/depart1.py) 返回通道，在线建图并导航停车。

入口使用新的输出目录，只执行一次已记录的动作序列。未记录的重试和备用策略会直接报错。T10 检查 `S01-T10/navigation-audit.json`，T08 查看 `interact.log` 与 `S01-T08/trial1/` 下的轨迹、接触摘要和评估结果。回放与归档工具保留了原试跑的日期、碰撞时刻等标注，不能直接用来标注新的试验。此入口只覆盖上述两个任务，尚未接入自动选择物体和放置点的策略。
