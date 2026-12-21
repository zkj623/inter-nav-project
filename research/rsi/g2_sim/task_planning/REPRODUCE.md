# 复现指南

以下命令均从仓库的 `research/rsi/g2_sim/task_planning/` 目录运行，使用 Bash、Linux 和 Python 3.10。首次检出时可以在已挂载的数据盘内执行以下命令。已有检出时直接进入模块目录。

```bash
test "$(stat -c %d .)" != "$(stat -c %d /)" || exit 1
export TMPDIR="$PWD"
git clone --single-branch --branch phase2-genie2-task-planning-v1 \
  https://github.com/zkj623/inter-nav-project.git
cd inter-nav-project/research/rsi/g2_sim/task_planning
```

## 核对仓库中的结果

这两条命令只需要标准库，无需网络、GPU 或服务器归档。

```bash
python -B -S verify.py
python -B -S execution/reproduce.py verify
```

第一条检查 [12 张统计表](evaluation/README.md)的 SHA-256、任务覆盖、各组分母、姿态与物理结果一致性，并核对评估源码快照。第二条核对执行源码和语法。可以直接看到 50/56 个通过落点扰动复核的交互候选、22/42 个站位候选以及五次自定义搬篮的实测结论。此步骤只读历史记录。

## 运行不依赖场景资产的示例

实验环境使用 Python 3.10.19、NumPy 1.26.0、SciPy 1.11.2 和 OpenCV 4.11.0.86。已有这些库时跳过安装。新建环境时先确认当前目录在数据盘，依赖准备需要已有的包缓存或可访问的软件源。

```bash
test "$(stat -c %d .)" != "$(stat -c %d /)" || exit 1
mkdir -p .venv/tmp
export TMPDIR="$PWD/.venv/tmp" PYTHONDONTWRITEBYTECODE=1
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
```

```bash
python -B cpu/basket.py --demo
python -B cpu/tests.py
python -B -m unittest -v perception.test_perception
```

合成示例应选择 B01，`physical_execution_authorized` 为 false。CPU 测试覆盖输入格式、歧义、缺少证据、错误坐标和禁止执行等约束。感知测试覆盖实例关联与局部估姿接口。请不要使用 `python -O` 关闭代码中的检查。

## 复算七个房间

完整数据保存在实验室的 `inter-nav-g2-20261220` 工作区。下文的 `ROOT` 指工作区的绝对路径，里面有 `scripts/disk.sh`、`env/setup.sh`、`results/` 和 `handoff-20261221/`。它与 Git 检出目录不同。若检出就在原工作区的 `publish-task-planning/inter-nav-project` 下，可直接这样定位归档。

```bash
export ROOT="$(cd "$(git rev-parse --show-toplevel)/../.." && pwd -P)"
test -f "$ROOT/scripts/disk.sh" && test -d "$ROOT/results/bcpt07/cpu" || exit 1
```

其他位置的检出请将 `ROOT` 设为实际归档位置。原工作区的数据盘包装脚本只接受其所属的挂载路径，使用已配置的 Python 和只读系统挂载。请保留这一约束。先校验来源和历史执行证据。

```bash
python -B -S verify.py --archive "$ROOT"
python -B -S execution/reproduce.py verify --workspace "$ROOT"
```

从以下范围中选一个。包装脚本在 `$ROOT/results/` 下为每次运行建立独立目录，并在结束时按任务比对交付表。

```bash
bash replay_cpu.sh "$ROOT" S01-T08
bash replay_cpu.sh "$ROOT" S01
bash replay_cpu.sh "$ROOT" all
```

一次全量运行应得到 70 项、63 条投影路线、42 个接受姿态筛查的任务和 22 个站位候选。`out/tasks.csv` 与 [cpu.csv](records/cpu.csv) 逐行比对，`out/tasks/*.json` 校验运行输出哈希、任务标识与授权状态。数据包中的地图、匿名观测、种子和 CAD 由 [inputs.sha256.json](cpu/inputs.sha256.json) 约束。整理后的程序只读取包内数据，程序清单与旧版的 `inputs.bundle` 哈希不同。用原包直接复算后，追加 `python -B -S verify.py --replay "$OUT" --strict` 可对比整份任务 JSON。`OUT` 指向装有 `tasks.csv` 的输出目录。严格模式只忽略 `inputs.bundle`，包括姿态、路径、抓取点在内的其余字段按规范化 JSON 逐项比对。不同数值库版本可能导致末位差异。显式传入 `--tracks` 会改变观测来源标记，此时使用普通模式。脱离原服务器但有完整 CPU 包时，见[独立运行说明](cpu/README.md)。

## 从感知输出接到任务规划

用数据盘封存结果导出 d 策略的 S01 观测，并作为 `--tracks` 输入传给当前检出的规划器。工作区包装脚本会切换工作目录，因此在进入它前显式传入模块路径。

```bash
bash "$ROOT/scripts/disk.sh" bash -euo pipefail -s -- "$PWD" <<'RUN'
cd "$1"
work=$(mktemp -d "$ROOT/results/planning-handoff.XXXXXXXX")
"$ISAAC_PYTHON" -B -m perception export --archive "$ROOT" \
  --scene S01 --policy d --out "$work/tracks.json"
"$ISAAC_PYTHON" -B cpu/basket.py --bundle "$ROOT/results/bcpt07/cpu" \
  --task S01-T08 --tracks "$work/tracks.json" --body --out "$work/plan"
"$ISAAC_PYTHON" -B -S verify.py --replay "$work/plan"
RUN
```

S01-T08 应得到 B03 和 `review_new_grasp_or_drive`。这个示例从封存的识别结果开始，不会重新运行图像模型。原始感知使用标定 RGB-D、已有静态图、物体 CAD、Grounding DINO、CLIP 与颜色分类结果。重算模板拟合、读取局部深度、运行可选图像模型需要额外的输入以及 Open3D 0.19.0 或 PyTorch 2.5.1、Transformers 4.49.0 等依赖，详见[感知说明](perception/README.md)。

## 可选的 Isaac Sim 复现

以下命令会启动新的物理仿真。只在已经备好共享资产、机器人运行时和 Isaac Sim 4.2.0.2 的原工作区执行。示例假定对应 GPU 空闲，运行标签尚未使用。它们与以上无 GPU 核验相互独立。

**原版 S01 对照。** 使用 [Phase 2 的原入口](../../../benchmarks/interactive_nav_v02/g2_navigation/phase2/README.md)，先执行 T10，后执行 T08。参数依次为 GPU、未使用的两位输出编号、已有校验编号。不要覆盖 `phase2_01`。

```bash
(cd "$ROOT" && bash scripts/p2_entry.sh 0 02 01)
```

**本地搬篮方案。** 复用另行封存的 36 帧方案和对应的动作、控制器与运行时。单独运行 T08，或把任务和标签改为 `S01-T06`、`t06demo01` 查看拒绝撤离的案例。仅使用 CPU 示例的输出不能启动这个控制器。

```bash
python -B execution/reproduce.py run --workspace "$ROOT" \
  --task S01-T08 --gpu 5 --tag t08demo01 --drive ideal_torso
```

`ideal_torso` 是放宽躯干驱动力矩的实验配置，`urdf` 使用标称限制。早期标称失败使用较早的控制器，新命令使用末轮控制器，两者不能视为逐帧等价。关键文件为 `results/bkexp_<tag>/result.json`、`post_scan.json` 和 `results/bkgrade_<tag>/summary.json`。提早中止时可能没有后续阶段文件。验收时分开查看 `passed`、`urdf_success`、`checks` 与目标标记误差。具体限制见[执行模块说明](execution/README.md)。
