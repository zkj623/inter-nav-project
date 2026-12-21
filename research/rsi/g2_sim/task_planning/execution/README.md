# 双臂搬篮的执行、保护与复测

本目录保存 S01 最后两次搬篮试验使用的控制器和关键算法。上游基准为 [编织篮 v1-test 的 208f92aa](https://github.com/zkj623/inter-nav-project/tree/208f92aa432907ab32cd76f78c6e613d5dbe96f4)。这里的局部编号、替代放置点、停车精度与 [Phase 2 原版 S01](https://github.com/zkj623/inter-nav-project/tree/0e6977dd0e0cf4e7a95af66306da68d199fe9fcf/research/benchmarks/interactive_nav_v02/g2_navigation/phase2) 预设动作分开统计。

从仓库的 `research/rsi/g2_sim/task_planning` 目录执行下列命令。`reproduce.py` 的核验部分仅用 Python 3.10 标准库，使用 `-B` 避免写字节码缓存。

## 在 Git 检出目录核对源码

```bash
python -B execution/reproduce.py verify
```

该命令按 [manifest.json](manifest.json) 中的 SHA-256 核对 8 个发布文件，解析 Python 语法。它不会导入控制器或启动 Isaac Sim。快照保留原文件字节，检出时请保留 LF 换行。解释器报错或摘要不匹配会返回非零状态。

## 在原始数据盘查验两次记录

先将 `ROOT` 设为保留 `scripts/`、`env/`、`src/`、`state/` 和 `results/` 的实验工作区绝对路径。它与 Git 检出目录不同，位于系统盘之外。持有实验工作区时可继续执行以下命令。

```bash
python -B execution/reproduce.py verify --workspace "$ROOT"
```

这一步核对发布文件与原始脚本的一致性，另核对 43 个依赖或配置、25 个输入或审计文件，以及两份审计中列出的 63 个运行文件。共享机器人 URDF 可以是同一数据盘上的链接。核验会打印历史通过项数，T06 历史失败且记录完整时，核验本身仍然成功。核验没有重新计算物理轨迹。

| 任务 | 冻结方案与轨迹标签 | 通过项 | 物体净移 | 结论 |
|---|---|---:|---:|---|
| S01-T08 | `bkstages01t08b01` / `s01t8i3` | 38/38 | 0.520 m | 复测并重规划离场，底盘终点误差 5.35 mm |
| S01-T06 | `bkstages01t06b01` / `s01t6i3` | 29/38 | 0.709 m | 放下后候选轴向离散 8.03°，超出 5° 门限，保护中止 |

两个案例都读取 `results/bkidS01b/S01_36.json` 的 36 帧预扫结果，仿真期间使用底盘位姿、关节与接触状态。`B03` 和 `B01` 是 S01 内部跟踪编号。接近和释放后各采两组虚拟测距，俯角为 68°、83°。放置复测通过后才更新物体占用位置，重新规划撤回、收臂和离场。T08 的实际终点距选定落点约 7.54 mm，距基准标记仍约 4.35 m。T06 的保护中止按任务失败记录。

## 在原服务器显式启动一次新仿真

仅当具有原始工作区、共享机器人和场景资源、可用 GPU、原有 Isaac Sim 4.2 环境及其数据盘隔离脚本时使用。Git 检出目录不含这些依赖。`run` 先核对发布源码与原工作区的源文件和输入哈希，再调用已核对的 `scripts/disk.sh` 和 `scripts/bk_dock2.sh`。原启动器另外检查场景、动作和运行时输入。控制器加载封存的规划和动作，不会重新生成预扫或执行训练。请为每次仿真选择空闲 GPU 和未使用的 2 至 16 位小写字母数字标签。

```bash
python -B execution/reproduce.py run --workspace "$ROOT" \
  --task S01-T08 --gpu 5 --tag t08demo01 --drive ideal_torso
```

要复查 T06 中止案例，将任务和标签同时替换为 `S01-T06` 与 `t06demo01`。`--gpu` 可选 0 至 7。`--drive` 必须手动指定。`urdf` 使用标称驱动限制，`ideal_torso` 将躯干力矩上限提高到 10⁷，供仿真诊断。两次记录都采用后者，均未取得标称躯干限制下的搬篮成功。基于同一腕位、相对臂姿和俯仰轴高度差的静力分析给出空载力矩下界约 92.22 N·m，超过标称上限 50 N·m。该结论只适用于上述姿态约束。

输出在 `$ROOT/results/bkexp_<tag>/` 与 `$ROOT/results/bkgrade_<tag>/summary.json`。`run` 通过本地审计返回 0，审计未通过返回 2，文件或启动错误返回 1，命令行参数错误也会返回 2。要区分增强驱动与标称条件，查看审计的 `passed`、`profile` 和 `urdf_success`。38 项是单次任务的检查项，不能作为独立成功次数。历史结果留在原目录，新标签不会覆盖旧记录。

## 源码索引

| 文件 | 关键作用 |
|---|---|
| [bk_staged.py](snapshot/bk_staged.py) | 在四层高度图选择展开和撤回位置，根据放置后实测位姿重新规划 |
| [bk_fk.py](snapshot/bk_fk.py) | 使用正向运动学和 FCL 网格接触检查筛查抓姿 |
| [bk_seedwide.py](snapshot/bk_seedwide.py) | 从基准动作种子构造抬升曲线和动作占用范围 |
| [bk_torque.py](snapshot/bk_torque.py) | 计算姿态对应的静态重力矩与必要下界 |
| [live_depth.py](snapshot/live_depth.py) | PhysX 射线查询生成局部深度。本轮只调用其 `scan`，复测算法见 [感知模块](../perception/) |
| [bk_dock2.py](snapshot/bk_dock2.py) | 轮组和关节控制、双手接触监测、抬升、运输、放下与反馈保护 |
| [bk_dock2_grade.py](snapshot/bk_dock2_grade.py) | 分阶段校验接触、连续轨迹、稳定性、停放和通行条件 |
| [bk_dock2.sh](snapshot/bk_dock2.sh) | 原实验的输入绑定、单次执行与审计入口 |

`snapshot/` 保留原始脚本及其导入关系。其余工程依赖和受限资产由原数据盘工作区提供，必须通过上述入口启动。不要在 Git 目录内直接导入或运行历史控制器。
