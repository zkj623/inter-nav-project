# 复现与文件边界

## 本地只读检查

从仓库根目录运行。第一项只用 Python 3.10 或更新版本的标准库。第二项额外需要 NumPy。都不调用 GPU、网络、模型服务或模拟器，不写权重。请保留文件换行并开启 Python 断言。

```bash
cd research/rsi/g2_sim/interaction_study/alignment
python3 -B -S verify.py
python3 -B replay.py
```

- [verify.py](verify.py)核对两份锁定协议和可公开的源文件摘要，从 36 × 6 历史结果与留出选择复算专家成绩。逐行连接 24 对物理记录、首帧决策和汇总表，检查成功、严格、末段、触点、效用、精确配对检验、图像诊断和静态筛查，再按运行编号与原始结果摘要去重到 65 条。它不声称能凭轻量摘要重建原始接触轨迹。
- [replay.py](replay.py)只在内存中用原有固定种子重算 GRPO、RLOO 和岭回归，输入为已保存的首帧偏移和历史回报，逐项比较 7 种策略各 24 个动作。它不搜索参数，也不复训 ACT。期望 GRPO 请求 8 次、完整通过 18/24，全部对位通过 23/24。
- [examples/S01-T08.json](examples/S01-T08.json)是原规划器用于接口的字段子集。完整场景、底盘路线和真机控制均不包含在示例中。

## 从授权的运行器复核后续实验依赖

[build_transfer.py](build_transfer.py)只作文本变换和摘要检查。输入是原交互学习环境中 `lite/policy_basket_woven_trial.py`，其 SHA-256 见 [repro01 行](reports/episode_ledger.csv)。`G2_SCENES` 应为原实验使用的 GRScenes 篮子基准 `runtime` 目录绝对路径。历史脚本把该路径写入了运行器，因此路径拼写不同也会产生不同摘要。脚本不执行输入代码。

```bash
# X 和 G2_SCENES 由有权限的运行环境提供
python3 -B -S build_transfer.py "$X/lite/policy_basket_woven_trial.py"
```

按 [transfer/config.json](results/transfer/config.json)逐字节要求，生成的闭环与开环源码应分别为

| 文件 | SHA-256 |
|---|---|
| `transfer_live.py` | `e01f93d0c7412e6f9ad7b86b57741ab5e717182131450956126f5961562c863a` |
| `transfer_open.py` | `5f51327301bed16a6589f66cb734ea83be3e7b1f497d161722856d23392c9bec` |

默认只输出摘要。确需在私有数据盘生成时，追加 `--out "$NEW_PRIVATE_DIR"`，路径须在 Git 目录之外且尚不存在。生成文件沿用上游本地依赖和场景路径，不能作为可分发代码提交。后续视觉与双腕程序如需使用它们，应在私有实验副本的 `scripts/` 下恢复，不能改动已封存目录。

## 有权限的原始数据复核

原实验使用 Python 3.10.19、NumPy 1.26.0、SciPy 1.11.2、OpenCV 4.11.0。原始相机及 HDF5 审计还用到 h5py、Pillow。完整场景和物理仿真额外依赖 Linux 数据盘、Bubblewrap、Isaac Lab、USD、GPU 和有许可的机器人与场景资产。用户专属环境配置、已拟合参数、ACT 权重、原始数据、碰撞几何、完整控制器和视频留在私有环境。

在已授权的完整数据盘上，可从本目录的归档脚本重读已存在结果。下方假设 `LAB` 是原数据根目录，已加载原环境中的 `X`、`CODE`、`TR`、`PY` 等变量，`REVIEW` 是私有工作区里不存在的新输出目录。运行前应确认 `results/pairs/` 下 24 个配对都有原始决策文件。本例没有物理启动命令。

```bash
"$PY" -B scripts/review.py examples/S01-T08.json --results "$LAB/results"
"$PY" -B scripts/analyze.py "$REVIEW" --deep
```

`--deep` 校验原协议锁定的全部文件，重读首帧、`result.json`、`samples.json`、`nonhand_contacts.json` 及原始评分逻辑。不得禁用摘要断言或向原结果目录重写汇总。原始对位模型、相机回归参数、计划模板分别位于 `results/fit01/weights.json`、`results/data01/camera.json`、`results/protocol/template.json`，公开版只留摘要。要复核原始数据，三份受限输入必须匹配 [protocol.json](results/protocol/protocol.json) 中的摘要。`review.py` 仅输出站位建议。

## 原始仿真入口与依赖顺序

以下保留实验搭建方法，供日后在完全独立的授权环境中追溯。它们不是离线验收步骤，既有任务不需重跑。启动器按原数据盘组织，不能直接在 Git 检出根目录使用。

1. 在独立 Linux 数据盘工作区布置 `scripts/`、`logs/`、`env/`、`results/`、`reports/`、`state/`。在 `src/learning` 放置交互学习提交 `c5893f37641168d38af6a6caf82b01c8ee2c9c02`，在 `src/planning` 放置规划提交 `d88fd7214526f423d5b2384c565366fb0010e04b`。指向已获授权的资源根目录后加载 [scripts/runtime.sh](scripts/runtime.sh)。`PRE` 是上一阶段完整规划工作区，`SHARE` 提供资产和 Isaac Lab，`G2_RUNTIME_ROOT` 包含 `inter-nav-results` 与原始 GPU 锁，`G2_SCENES` 指定基准场景。运行时需私有的 `env/act_safe_load.py`，脚本会检查其源文件与上游内容仅相差 `weights_only=True` 的加载设置。
2. 固定协议依赖 [prespec.py](scripts/prespec.py)、[dataset.py](scripts/dataset.py)、[train.py](scripts/train.py)、[align.py](scripts/align.py)、[grpo.py](scripts/grpo.py) 和 [score.py](scripts/score.py) 的原始字节。本轮固定方案是 [starts.csv](results/protocol/starts.csv) 和 [protocol.json](results/protocol/protocol.json)，不要重新抽样。完整运行环境应使用封存的协议、计划模板、标定和权重。新输出使用全新目录。私有运行目录还要保留原版站位协议及其 reference.csv。
3. [one.py](scripts/one.py) 对应 `xy17_w_002 wb19c` 原版复现。[probe.py](scripts/probe.py) 的参数 `24` 对应逐个摆位的直接与对位条件，通过 [paired.py](scripts/paired.py) 执行。[station_batch.py](scripts/station_batch.py) 依赖 [6 格独立站位协议](results/stations/protocol.json)。每个入口都依赖相应的独立数据盘和 GPU 锁，只对没有已评分记录的工作区有效。
4. [bridge.py](scripts/bridge.py) 读取 70 项原任务，生成 `results/bridge01`。[sweep.py](scripts/sweep.py) 需要原 24 条轨迹、39 个连杆网格、URDF 和上一阶段的静态地图。[make_gate.py](scripts/make_gate.py) 汇总到任务级审查表。[room_stage2.py](scripts/room_stage2.py) 以任务编号和新的场景层目录为参数，用原 benchmark、机器人外观和三只动态篮子生成局部房间。
5. S01 通过 `room_builder2.py → adapt_z.py → room_batch3.py` 适配底座高度，生成主场景闭环。补光分支使用 `lamp.py`，校准分支先用 `photo_adapt.py` 提取 64 条训练示范的直方图，再调用 `calibrate_branch.py`。开环用 `open_build.py` 取标称 90° 轨迹的原始关节目标，`reference_policy.py` 按限位和限速逐步读出。`transfer_generator.py` 生成其他房间的复用代码，`transfer.py` 中 `freeze` 记录协议，`a`、`b` 对应原六条附加试验。[compare_rooms.py](scripts/compare_rooms.py) 独立核对场景、初始姿态、接触和动作记录。

归档只保留必要的变换脚本。相同的源码变换统一到 [transfer_text.py](scripts/transfer_text.py)，场景路径改由环境变量提供。原版 `transfer_generator.py` 按另一份启动器的 GPU 列表替换字符串，导致所选卡号可能被忽略。归档版在生成启动器前校验匹配并采用 `G2_SLOTS`。这个改动不改变物理控制器，未用它再做仿真。
