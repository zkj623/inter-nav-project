# 复现与测试

[项目入口](README.md) · [实验结果](RESULTS.md) · [数据字典](RECORDS.md) · [代码导读](ARCHITECTURE.md)

选用与你手头文件匹配的入口。以下各节独立于 Go2 和 R1 Lite 演示。除注明工作目录的地方，命令均在仓库根目录、同一 Bash 会话中运行。需要的 Python 包按层次加载。

| 想核对什么 | 需要什么 | 是否启动仿真 |
| --- | --- | --- |
| 通过数、时间、运行清单、数据划分 | Git 检出与 Python 3.10 以上 | 否 |
| 试探决策和腕部修正 | 再加 NumPy | 否 |
| 全部本目录单元测试 | 再加 SciPy | 否 |
| 原始程序与结果、实际输入、ACT 预测 | 受信任的实验室工作区、模型、采集数据与配套环境 | 否 |
| 原版冻结程序或重组后的整机模拟 | 实验室工作区、Isaac Sim 4.2、RTX 显卡及空闲资源 | 是，必须显式申请新运行名 |

## 1. 公开数据的快速核验

在服务器上请先进入已挂载的数据盘仓库。标准库汇总与核验不需要临时环境。后面的安装示例会将临时文件和缓存放在数据盘。`pwd -P` 必须指向仓库根目录。不要使用 `sudo` 或把虚拟环境建在系统盘。

```bash
M=research.rsi.g2_sim.closed_loop
C=research/rsi/g2_sim/closed_loop
python3 -B -S -m "$M" summary
python3 -B -S -m "$M" verify
```

`summary` 会列出 S01 贴地移开、S03 搬运、S04 搬运、S05 贴地移开，以及耗时对照和四格配对。`verify` 应报告 37 个文件、331 次启动、175 条详查、29 条未启动、124 个版本和 184 个决策步骤。未提供工作区时 `private_records_checked=False` 且 `archived_files_checked=0`。

可追加 `--json` 得到机器可读输出。`verify` 在发现校验和不同、运行重叠、来源不匹配、标签来自未来时刻或房间划分混用时返回非零。它不会修改清单。

## 2. 在 CPU 上复算观测与动作

实验室已经具备依赖时，用现有 Python 直接执行后面的复算命令。新建环境时推荐 CPython 3.10。以下为 Linux 示例，用一个单独的数据盘目录容纳缓存和虚拟环境。

```bash
DATA_DIR="$(pwd -P)/$C/.venv"
test "$(stat -c %d .)" != "$(stat -c %d /)" || exit 91
python3.10 -B -m venv --without-pip "$DATA_DIR"
export TMPDIR="$DATA_DIR/tmp" XDG_CACHE_HOME="$DATA_DIR/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
PY="$DATA_DIR/bin/python"
"$PY" -B -m ensurepip
"$PY" -B -m pip install -r "$C/requirements.txt"
```

若直接使用已配好的环境，先将 `PY` 设为该解释器的绝对路径，并确保 `TMPDIR` 位于数据盘。这里固定的版本为 NumPy 1.26.0 和 SciPy 1.11.2。

```bash
"$PY" -B -m "$M" replay
"$PY" -B -m "$M" replay --json
"$PY" -B -m unittest discover -s "$C/tests" -v
```

`replay` 应确认 8 条动作及试探顺序和 15 项末端修正。S03 应先试推，再试提，最终搬运。限高的 S04 应试提、试推、再次确认并选择贴地移动。此处不读取 ACT 权重，不渲染图像。本次发布在完整依赖环境下通过了 35 项测试。缺少 NumPy 或 SciPy 时，对应测试会显示 `skipped`，不能据此宣称全部测试通过。

建议提交前运行下面的代码风格和 Shell 语法检查。项目按 Python 3.10、120 列、LF 配置，整理时使用 Ruff 0.12.12。检查范围限定在本模块，避免格式化历史快照。

```bash
ruff check "$C"
ruff format --check "$C"
bash -n "$C/lab.sh"
```

## 3. 核验实验室存档

仅适用于已有权限的 Linux 实验环境。`G2_WORKSPACE` 应指向完整的整机实验目录，和 Git 仓库分开，使用解析后的数据盘绝对路径。下列命令读取既有记录。它们不会创建新的物理回合。

```bash
: "${G2_WORKSPACE:?请先设置已有实验目录的绝对路径}"
export G2_WORKSPACE
python3 -B -S -m "$M" verify --workspace "$G2_WORKSPACE"
python3 -B -S -m "$M" inspect --workspace "$G2_WORKSPACE" --task S03-T06
bash "$C/lab.sh" lab-check
CUDA_VISIBLE_DEVICES="" bash "$C/lab.sh" lab-check --verify-act
```

| 检查 | 已验证的输出 |
| --- | --- |
| `verify --workspace` | 核对已存在的提交、退出和物理结果文件以及 124 个版本内的 6,120 个源码文件条目 |
| `inspect` | 每个任务核对 13 项输入，S03 使用 `act_b` 运动库，`simulation_started=false` |
| `lab-check` | 8 次前置定位、7 次近场定位、6 次放手后复测、8 次通路判断、5 次试提得分均与存档一致 |
| `lab-check --verify-act` | 额外按回合重置 ACT 并按帧序重建状态。四个在线回合查询分别为 21、21、21、22 次。与存档中限幅前的 50 × 16 输出相比，本次复算最大绝对误差为 0，代码容差为 1e−6。 |

绕行跳过抓取，受控停止跳过清障后复测，所以各阶段的样本数不同。以上检查使用保存的测量，不会检验重新渲染、实时执行、物理重跑和关闭时的行为。

### 工作区内容

- `runs/<运行名>/` 与 `archive/<版本>/` 提供原始记录、执行源码和清单。`scripts/run_once.sh` 属于原实验工程。
- `inputs/<任务>/runtime/`、`act_a/`、`act_b/`、`act_g/`、`assets/` 与 `perception/` 提供地图、运动、场景和已标定输入。具体文件见 [inputs.json](records/inputs.json)。
- `env/data.sh` 是原实验环境的受信任启动脚本，负责配置 Python、Linux bubblewrap 挂载、外部库和数据盘缓存。它提供 `ROOT`、`PRE`、`TR`、`G2_MODEL_ROOT`、`W` 和共享锁目录 `O` 等环境变量。[requirements.json](records/requirements.json) 列出需核对的外部文件。
- 完整流程还依赖已有的 Isaac Sim 4.2 环境、机器人运动学和重力补偿、PyTorch、OpenCV、USD、场景与 ACT 部署包。`requirements.txt` 只覆盖公开离线部分。请勿将未知来源的目录作为实验室工作区执行。

## 4. 选择原始版本或模块化整机入口

### 原始版本

如需复核表中某次运行当时的代码，使用实验室原工程，`--like` 接受 [runs.csv](records/runs.csv) 的 `name`。先只核对配置。

```bash
(cd "$G2_WORKSPACE" && bash scripts/run_once.sh --check --like system03)
```

下一条命令会运行原来的 v109 和原始摆位。只有确实需要再次仿真、且已具备资源时才执行。`--new` 后的名字必须未使用，结果落在该工作区的 `runs/` 下。

```bash
(cd "$G2_WORKSPACE" && bash scripts/run_once.sh --like system03 --new review03a --lane a)
```

### 模块化版本

当前 Git 代码提供从 v110 整理的双臂主线和部分对照选项。需要原躯干限制下的单手变体、纯深度组或固定前段的交叉实验时，请使用对应的历史运行名。仅查看参数可运行 `python3 -B -S -m "$M" simulate --help`。

下一条命令启动单个新回合。先由操作者将 `G2_GPU` 设为已确认空闲的显卡编号。脚本不会自动挑卡、抢占其他进程或循环投递。

```bash
: "${G2_GPU:?请先选择本机可用的 GPU 编号并导出变量}"
G2_GPU="$G2_GPU" bash "$C/lab.sh" simulate --task S03-T06 \
  --layout original --strategy auto --lateral wrist --new modular03a
```

| 参数 | 选项 |
| --- | --- |
| `--task` | `S01-T08`、`S03-T06`、`S04-T07`、`S05-T03` |
| `--layout` | `original` 原位，`drift` 和 `drift_neg` 为 +8 mm 和 −8 mm，`clear` 预先腾路，`fixed` 固定，`heavy` 加重，`level` 等高初态，`retained` 限制上移 |
| `--strategy` | `auto` 自动选择试探顺序，`joint` 先试提，`economy` 先试推，`direct` 直接搬，`direct_slide` 直接贴地移开，`detour` 仅尝试绕行 |
| `--lateral` | `wrist`、`depth`、`constant`、`agreement`。定义见[代码导读](ARCHITECTURE.md)。 |
| `--new` | 1 到 63 位小写字母、数字、下划线或短横线，首位为字母或数字。目录存在即拒绝。 |

`lab.sh` 将 `G2_GPU` 传给运行器。运行前核对数据盘、外部指纹和共享资源锁，持续约 180 秒检查可用显存、占用和内存。如存在 `PAUSE` 文件或资源不满足条件，入口会拒绝启动。不要删除其他作业的锁。

结果写入 `$G2_WORKSPACE/work/modular/<新运行名>/`。每次新运行的 `manifest.json` 记录所选参数、模块源码和输入清单指纹，禁止覆盖同名目录。优先查看 `result.json`、`worker.json`、`violations.json`、`events.json`、`decision.json` 和 `replan.json`，只会写出实际到达的阶段。正常完成返回 0，受控退出或未完成返回 2，配置和执行异常返回非零。还应复核独立证据才能计入实验结果。

本次发布核对了历史证据、传感器回放、原始模型推理和代码测试。整理后的整机入口尚未重新执行物理回合。即使用相同冻结版本，渲染和接触求解也可能让新轨迹出现差异。
