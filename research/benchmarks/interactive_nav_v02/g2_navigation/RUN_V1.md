# 在 GRScenes v1 上运行 Genie02 纯导航

本分支把 Go2 的 RSI-Nav Voronoi 规划器接到 Genie02 的在线地图和全向底盘。单次运行从当前任务的起点出发，利用模拟测距更新地图，在已观测区域探索和跟踪路径，最后检查到达与停车。物体保留初始布局，当前入口只接受 `no_interaction_optimal`。推物、抓取和搬运均未接入。

## 1. 在已有资产的服务器上启动

下面的 Bash 命令使用服务器现有的 Isaac Sim 4.2、原始 RSI 代码和外部资产。也可以在本分支的其他克隆中进入同一个 `g2_navigation` 子目录执行。运行前确认 GPU 空闲，本入口允许 0–4，默认使用 1。每次给 `--out` 一个全新目录，脚本会创建它并拒绝覆盖已有结果。

```bash
cd /data20t/embodied/zkj/genie02-rsi-nav-benchmark-v1-20261221/research/benchmarks/interactive_nav_v02/g2_navigation
PY=/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python
"$PY" run_v1.py --list
"$PY" run_v1.py S01-T10 --check
OUT="$HOME/g2-v1-runs/$(date +%Y%m%d-%H%M%S)"
"$PY" -u run_v1.py S01-T10 --gpu 1 --out "$OUT/S01-T10"
```

`--list` 从 10 个场景的 `episodes.json` 筛选任务。当前各场景 T09、T10 共 20 个符合条件。换任务只需更改任务 ID 和输出目录。下面的例子按顺序跑两个任务，同时保留各自的退出码。

```bash
for task in S03-T09 S07-T10; do
  "$PY" -u run_v1.py "$task" --gpu 1 --seconds 180 --out "$OUT/$task"
  echo "$task exit=$?"
done
```

默认上限为 180 **仿真秒**。启动、加载场景和仿真在服务器上的实际耗时可能更长。两个阶段分别启动 Isaac，等待时可在另一终端用 `tail -f <任务输出目录>/prepare.log` 或 `tail -f <任务输出目录>/run.log` 观察进度。出现 `NAV` 表示进入控制循环。可在任务输出目录创建空文件 `STOP` 以请求诊断停止。

首次检出本分支可用下列命令，之后从上方设置 `PY` 的一行继续。其他机器需先按第 2 节准备资产。

```bash
git clone --single-branch -b genie02-rsi-nav-benchmark-v1 git@github.com:zkj623/inter-nav-project.git genie02-v1
cd genie02-v1/research/benchmarks/interactive_nav_v02/g2_navigation
```

服务器排查时可以参考已有运行的耗时。S01-T10 和 S03-T09 的控制循环分别用了约 8.3 和 14.4 分钟实际时间，另需等待两次 Isaac 启动。S03-T09 的日志也出现过 `Failed to acquire exclusive lock to data store (64>=64)`，之后仍进入了 `NAV` 并通过审计。遇到同一条日志时，先看后续控制输出、进程退出码与结果文件。

## 2. 复现依赖

| 参数 | 服务器默认值和用途 |
| --- | --- |
| `--runtime` | `/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220`，传入含 S01–S10 的根目录。环境 1.20×，机器人与多物体原尺寸。 |
| `--rsi` | `/data20t/embodied/zkj/rsi-nav-private-migration-20261113`，对应 [rsi-nav-v1 的固定提交](https://github.com/zkj623/inter-nav-project/tree/aad62d7476583abeb75ea9404bcc4ca9d85a0806)。本分支依赖这份独立检出。 |
| `--model` | `/data20t/embodied/zkj/inter-nav-results/g2-migration-20261111`，包含 `generated/g2_crs_omnipicker.urdf` 和 `robot_assets/g2_contact_inertia_fixed.usdc`。 |
| Python | 使用上面的 Isaac Python 执行入口，子进程沿用同一个解释器。需要 Isaac Sim 4.2、pxr、NumPy、SciPy、OpenCV、Shapely 2.x 和 RSI 运行依赖。 |

代码基线为 [grscenes-interaction-benchmark-v1 的 7abda1c3](https://github.com/zkj623/inter-nav-project/commit/7abda1c306bbbbdf134e572949c19af91e0c16ef)。模型、场景、Isaac 环境及原始运行日志保存在服务器。仅克隆代码无法获得这些资产。另行检出 RSI 时可用以下命令，保留原文件换行格式。

```bash
git -c core.autocrlf=false clone --single-branch -b rsi-nav-v1 git@github.com:zkj623/inter-nav-project.git "$HOME/rsi-v1"
git -C "$HOME/rsi-v1" -c core.autocrlf=false checkout --detach aad62d7476583abeb75ea9404bcc4ca9d85a0806
"$PY" run_v1.py S03-T09 --rsi "$HOME/rsi-v1" --check
```

在其他机器上，同时通过 `--runtime`、`--model`、`--rsi` 指定对应根目录。物理 USD 还引用外部文件，包括 `/data20t/embodied/zkj/grscenes-benchmark-v0/Sxx/physics_only.usdc` 和 `/data20t/embodied/zkj/grscenes-benchmark-v02-min5-runtime/physics_assets/`。需让原引用路径及其依赖可访问。这里的 v0 提供底层几何，实际加载的是 v1 覆盖层。旧的 `fixtures/`、端点复测包和统一白箱包不能代替本次运行包。

`--check` 不启动仿真，检查核心 RSI 模块哈希、模型文件、[v1 输入哈希](v1-inputs.json)和物理层直接引用。它无法验证所有嵌套资产、显卡或运行时初始化。以下命令额外检查前进控制和 Voronoi 规划，无需启动 Isaac。

```bash
RSI=/data20t/embodied/zkj/rsi-nav-private-migration-20261113
PYTHONPATH="$RSI" "$PY" check_forward_planning.py
PYTHONPATH="$RSI" "$PY" check_voronoi_guidance.py
```

## 3. 执行链与输出

1. [run_v1.py](run_v1.py) 选择场景、校验输入、设置子进程环境，写入 `launch.json`。本入口固定关闭录像，跳过相机、材质恢复和视频编码。
2. [prepare_g2_runtime.py](prepare_g2_runtime.py) 从任务提取起点、朝向、目标、容差和通用地图边界，写入 `task.json`。使用随附的待机姿态配置，生成机器人、碰撞轮廓和引用 v1 初始物理层的 `scene.usda`。
3. [run_g2_holonomic.py](run_g2_holonomic.py) 在 120 Hz 物理仿真中，以 10 Hz 控制并融合上方及四个低位传感器的同步 PhysX 射线。机器人用模拟器位姿进行定位。规划器从空地图开始，不读取离线栅格、参考路线或评估清单。原始 RSI 骨架规划和同一掩码上的栅格回退提供路点，Genie02 用全身 SE(2) 检查并通过轮关节驱动执行。
4. [audit_g2_navigation.py](audit_g2_navigation.py) 读取已保存结果，输出 `navigation-audit.json`。可用 `"$PY" audit_g2_navigation.py "$OUT/S01-T10"` 重查。

| 要确认的内容 | 查看文件 |
| --- | --- |
| 完成原因、终点距离、路径、耗时、姿态 | `result.json` 的 `reason`、`final_distance_m`、`actual_path_length_m`、`simulation_seconds`、`maximum_tilt_deg` |
| 何时探索、切换路径或停车 | `trajectory.json`、`events.json`、`voronoi-guidance.json` 的 `engine` 和回退原因 |
| 接触与在线观测 | `contacts.json`、`self-contacts.json`、`clearance-samples.json`、`maps/` |
| 代码与输入 | `source-hashes.json`、`launch.json`、`task.json`、`pose-source.json` |

到达停车要求 `success=true` 且 `reason=goal_reached_and_stopped`。仿真 2 秒后连续 10 个 10 Hz 样点均须距目标 ≤ 0.5 m、线速度 < 0.03 m/s、角速度 < 0.05 rad/s，首末样点相隔 0.9 s。接触诊断单独看 `non_support_force_points`，总接触数包含轮地支撑。入口退出码 0 表示审计通过。非零时先查日志和 `result.json` 中的 `error`，区分启动或保存异常、导航未完成、到达后附加审计未通过。若 `reason=watchdog`，检查仿真时限。

## 4. 已有的 v1 试跑记录

2026-12-21 在服务器 `/data20t/embodied/zkj/g2-v1-pure-nav-trials-20261221/<任务ID>/` 留存的试跑用了 Voronoi v2 和临时无录像入口。本分支将该流程整理到仓库，补充输入检查，先保存接触和地图，再从同目录计算源码哈希。下表记录的是整理前的两次完整导航。两次的 `video_frames` 都是 0，目录内的 MP4 为空视频，复核以轨迹和结果文件为准。

| 任务 | 到达停车 | 终点距离 | 实际路径 | 仿真时长 | 审计 |
| --- | --- | ---: | ---: | ---: | --- |
| S01-T10 | 是 | 0.476 m | 5.162 m | 67.9 s | 末 10 个样点达标。临时脚本在保存哈希时报错，缺少接触日志。 |
| S03-T09 | 是 | 0.475 m | 6.752 m | 117.5 s | 11 项通过，非支撑受力接触点 0。 |

S07-T10 在 v1 上尚无完整复测结果。目录中的 `validation-summary.json` 和 `clearance-comparison.json` 属于早期场景。两次试跑无法推断全部 20 个纯导航任务或 80 个交互任务的成功率。

### 新入口的短时验证

在本分支目录中执行下列命令可复查启动、控制与日志保存。

```bash
"$PY" -u run_v1.py S01-T10 --gpu 1 --seconds 4 --out "$OUT/short-check"
```

2026-12-21 的短时验证记录在 `/data20t/embodied/zkj/g2-v1-launch-smoke-1797841108`。机器人进入 Voronoi 探索并移动约 0.20 m，生成 40 个控制样点，已核对地图、接触、源码哈希和审计输出。4 秒上限触发 `watchdog`，退出码为 1，未到达终点。此记录只验证运行流程，完整导航请使用第 1 节的默认时限。

## 5. 评估清单与版本差异

本分支的 [v1-evaluation-manifest.json](v1-evaluation-manifest.json) 仅供离线评估。它基于本次 10 份任务输入、默认 seed 0 重新冻结。评估器将 S01–S06 归为训练集，S07–S08 归为验证集，S09–S10 归为留出集。运行包自带的 `protocol.json` 仍指向旧端点版本，原 `manifest.json` 使用原始场景资源名，与重新冻结结果有 100 条场景标识、40 条划分差异。任务 ID、起终点、类别、参考长度与输入哈希一致。请用本分支清单进行对照，原包保持原样。

```bash
EVAL=/data20t/embodied/zkj/priority-rsi-feedback-20261207/harness/evaluation/evaluator.py
V1=/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220
TMPDIR_V1=$(mktemp -d)
"$PY" "$EVAL" freeze --runtime-root "$V1" --out "$TMPDIR_V1/manifest.json"
cmp v1-evaluation-manifest.json "$TMPDIR_V1/manifest.json"
```

`run_v1.py` 做单任务运行与诊断，不生成全套 SPL 汇总。正式比较时需将轨迹转为评估器要求的记录格式，并保持清单版本一致。
