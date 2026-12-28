# Genie02 上层任务规划

> 本目录记录从观测到交互方案的规划阶段及早期整机试验。后续的试推、试提、受控停止和清障后导航见 [整机闭环](../closed_loop/README.md)。

给定起点、导航终点、已知静态地图和一组标定观测，程序回答三个问题。哪些篮子挡路？把它们移到哪里才能给底盘留下退路？双臂能否在附近找到展开和收回的空间？

本分支基于 [Phase 2 仿真入口 `0e6977dd`](https://github.com/zkj623/inter-nav-project/tree/0e6977dd0e0cf4e7a95af66306da68d199fe9fcf)。保留原版已知位姿的 S01 对照，在独立目录提供实例关联、姿态估计、搬移路线搜索、姿态筛查和仿真复核。适用范围是每房间三个同款直立编织篮。场景与机器人模型仍需在有权限的环境中使用。

[实验结果和失败分析](RESULTS.md) · [复现方法](REPRODUCE.md) · [逐任务决策](records/cpu.csv) · [原版 S01](../../../benchmarks/interactive_nav_v02/g2_navigation/phase2/README.md)

## 先运行能在本机完成的部分

从仓库根目录进入本目录。第一条 Python 命令只需标准库。后两条使用 [CPU 依赖](requirements.txt)。三条都不启动 Isaac Sim，不调用模型服务，也不写入实验结果。

```bash
cd research/rsi/g2_sim/task_planning
python -B -S verify.py
python -B cpu/basket.py --demo
python -B cpu/tests.py
```

`verify.py` 检查统计表、评分源码和口径，合成示例则运行真正的二维规划算法。示例选择挡在门洞里的 B01，投影路径长约 5.236 m。示例中的长方体、房间和观测均为构造数据。需要复算 S01-T08 或全部 70 项时，请用[数据盘复算入口](REPRODUCE.md#复算七个房间)。

## 从观测到任务决策

| 环节 | 核心实现 | 交给下一环节的内容 |
| --- | --- | --- |
| 语义与几何 | [perception](perception/README.md) | 标定 RGB-D、图像分类证据与模板匹配形成局部实例，保留位置、朝向假设及把手分歧 |
| 移动哪些物体 | [bk_core.py](cpu/bk_core.py) | 3 cm 栅格上的连通性检查、最少移动集合、候选顺序 |
| 在哪里放置 | [bk_search.py](cpu/bk_search.py) | 检查底盘与物体的联合占用、放置误差、撤离和起终点重新连通 |
| 在哪里展开双臂 | [bk_space.py](cpu/bk_space.py) | 四个高度层上的收臂、转向、展开、接近、搬运和回撤空间筛查 |
| 如何验证 | [evaluation](evaluation/README.md) 与 [execution](execution/README.md) | 分开核对几何候选、接触记录、力矩限制、复测及停车结果 |

### 读懂一条决策

运行 `--task S01-T08 --body` 后，打开输出目录的 `tasks/S01-T08.json`。`contacts` 中的 B03 是观测中的局部编号。`projected` 记录移除集合、落点和路径。`pose_screen` 单独检查站位，`seed_guard` 记录原抓姿的力矩限制。即使找到了几何路线和站位，本例仍返回 `review_new_grasp_or_drive`，要求重新检查抓姿或驱动。

规划输出始终包含 `physical_execution_authorized=false`。CPU 复算从已经定位的匿名观测开始。物理演示使用另行封存的 36 帧方案、仿真底盘定位和接触保护。程序不会自动将上层建议发送给机器人，也没有接入 ACT 或 π0.5 策略。

## 如何理解目前的进展

- **感知与规划**　七个固定房间中，允许多视角 CAD 补证后，能完整交接三只篮子的房间由 5 个增至 7 个。通过离散落点误差复核的交互路线由 39/56 提高到 50/56。计入纯导航后有 63/70 条几何路线。
- **操作空间**　42 个单物体筛查任务中，将展开点与抓取站位分开，能提出站位的任务由 0 个增加到 22 个。
- **物理执行**　五次开发尝试中仅 S01-T08 的末轮通过 38 项本地检查。该次放宽了躯干驱动力矩限制并使用替代落点。S01-T06 在放置复测时中止。尚无标称力矩下完整通过搬篮流程的案例。

本目录只保留可维护代码、必要的历史源码快照、测试、文本哈希及小型统计表。数据盘保存原始 RGB-D、CAD、仿真场景、模型、完整轨迹和失败日志。早期混合物体版本与编织篮版本的统计范围见[记录说明](evaluation/README.md)。
