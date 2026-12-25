# 复核记录与复现控制器

命令均从仓库 `research/rsi/g2_sim/interaction_study/vision/` 目录开始。日常核对只需第一节。后续章节列出实验室环境的依赖和复现入口。本次归档没有加载模型、重新训练或启动仿真。

## 只核验公开记录

Python 3.10 以上，不加 `-O`。以下命令不创建运行目录。

```bash
python3 -B -S verify.py --verbose
python3 -B -S stage.py
c++ -std=c++17 -fsyntax-only scripts/raster.cpp
```

- [verify.py](verify.py) 编译检查 Python，核对 27 份协议、4 份配对设计、冻结源码和配置，按任务重算 105 条记录的分组、预测数和三种得分，并检查 47 条未计分尝试。C++ 检查需要本地编译器。
- [services.py](services.py) 用一个[适配服务模板](scripts/serve.py.in)在内存中还原 14 个入口，逐个与协议中的 SHA-256 比对。保留原始换行，包含当时记录摘要所需的末尾空行。不会启动网络服务。[stage.py](stage.py) 复用相邻 alignment 目录中的数据盘隔离逻辑。
- 每条记录的 `job` 是运行名，`plan`、`scene`、`result_sha` 和 `score_sha` 分别对应初始计划、预处理场景、运行结果及评分摘要。`video` 和 `report` 相对服务器原 `release/` 目录，视频不随 Git 分发。
- 若 `V` 指向本人有权访问的原始 `vision-20261224` 工作区，以下命令逐字段比对全部 105 份评估 JSON。首次归档时已完成该检查。这里只对缓存和汇总做交叉核对，未从 HDF5 重新进行物理评分。

```bash
python3 -B -S verify.py --eval-dir "$V/eval"
```

## 使用已有传感器记录做 CPU 推理

本节需要从已校验的本地归档提供 CPU 导出、权重和示例输入。使用与原实验一致的 Python 3.10、PyTorch 2.5.1、NumPy、SciPy、OpenCV。设 `V` 为原工作区，`release/` 下保留 `Genie02-ACT-CPU` 和 `Genie02-ACT-Spatial` 两个同级目录。

```bash
CPU="$V/release/Genie02-ACT-CPU"
SPATIAL="$V/release/Genie02-ACT-Spatial"
python3 -B scripts/demo_actor.py --folder "$CPU"
PYTHONPATH="$PWD/scripts:$PWD/spatial/scripts" \
  python3 -B adjust/scripts/cross_cpu.py --cpu "$CPU" --spatial "$SPATIAL" --verify
```

第一次读取 `sensor_clip.npz`，使用 `export.json` 校验 `actor.pt` 和 `initial.npy`。第二次使用相同输入，另加载 `policies/` 下的分割器、标定和逆解参数。可用 `--clip` 传入其他同格式传感器片段。`--verify` 检查单步读出与基础模型的动作误差。输入按头、左腕、右腕排列，RGB 为 `uint8[3,224,224,3]`，另有 16 个弧度制实测关节角。每段开始重置记忆，每 0.5 仿真秒处理一组观测。输出 `50×16` 目标，未接执行器。离线改变动作不会改变后续已录观测，因此不能用这种回放增加闭环试验次数。

## 在原环境核对一次物理记录

原资产、授权模型、室内覆盖层、运行目录及只读依赖须全部可用。下列示例仅在原数据盘使用。已设置 `V` 的前提下，在子 shell 内加载该环境，避免更改当前 shell 的环境和路径。

```bash
(
  cd "$V" || exit 1
  source env/setup_vision.sh || exit 1
  cd "$LAB" || exit 1
  "$PY" -B "$VI/audit_vision.py" lead_s01t08_1
)
```

[逐次审计](scripts/audit_vision.py)会读原始接触样本，从同一份评分代码检查得分，并比对首、中、末预测的图像和关节摘要。不要给已有结果加 `--full` 参数，该选项会尝试另写 `eval/`。整组审计和 CPU 一致性检验另见 [audit_matrix.py](scripts/audit_matrix.py)、[replay_check.py](scripts/replay_check.py)、[replay_spatial.py](spatial/scripts/replay_spatial.py) 与 [replay_cross.py](adjust/scripts/replay_cross.py)。后几项会生成输出，限独立副本使用。

## 恢复独立运行布局

以下说明适用于获授权的独立 Linux 数据盘副本。先参照 [alignment](../alignment/) 准备 `LAB`，包含其 `scripts/runtime.sh`、`scripts/setup.sh`、两个版本化检出、带标定与四房间计划的历史输入，以及由 [build_transfer.py](../alignment/build_transfer.py) 从授权上游脚本还原的 `scripts/transfer_live.py` 和 `scripts/transfer_open.py`。使用原环境的 Isaac Sim 4.2、相机配置、ACT、URDF、篮子 CAD、GRScenes、模型缓存以及 GPU 互斥锁。归档不提供这些外部资产。

1. 设好 `G2_RUNTIME_ROOT`、`SHARE`、`PRE`、`G2_SCENES`，含义见 [runtime.sh](../alignment/scripts/runtime.sh)。`LAB` 必须是独立目录，不能指向已有实验。仅当目标目录尚不存在时，下面的命令会生成代码布局。
2. 为冻结推理提供 [protocol](protocol/) 中指明的原始依赖。11 个未附带的相对路径为 8 个 `.pt`、`env/upstream.py`、`spatial/policies/arms.json` 和 `spatial/policies/grid.npz`。原始 ACT 服务经安全加载调整后的版本由授权运行环境提供。基础 ACT-C 检查点另见 [lead.json](protocol/lead.json) 中的 `checkpoint`，路径为 `$X/runs/wb19c/step_065000.pt`。所有模型都只从可信、已核对摘要的本地来源加载。
3. 需要房间的 `results/room_*_v2/`、`scene0803`、三个 `extra_*_live` 的初始化与元数据，以及 `state/torch/hub/checkpoints/` 下原缓存。最新归档把辅助场景的绝对路径改为 `G2_SCENES`，启动包装器由公开的隔离脚本生成。控制与评分模块仍按原字节校验。

```bash
source "$LAB/scripts/runtime.sh" || exit 1
export V="$LAB/vision-20261224"
export VI="$V/scripts"
python3 -B -S stage.py --out "$V"
bash -n "$V/env/disk.sh"
```

安装已有依赖后，可运行下面的**预检**。无 `--run` 时仅检查方案、模型、场景及关联文件，不分配 GPU。只有另行开展仿真复现时才在独立目录使用新标签追加 `--run`。手动结果使用 `custom_` 前缀，不会并入冻结表。

```bash
"$PY" -B "$VI/manual_trial.py" --mode lead --task S01-T08 --gpu 0 --tag review01
```

历史启动方案保存在 [主组](scripts/run_matrix.py)、[重复和横移](scripts/run_probe.py)、[二维偏移](spatial/scripts/run_reach.py)、[自适应](adjust/scripts/flex_batched_queue.py)、[关节偏差抑制](adjust/scripts/track_batched_queue.py) 和 [反向验证](adjust/scripts/mirror_queue.py)。它们会启动物理仿真，不能作为静态检查命令。保留 [二维设计](spatial/tests/design.json)、[自适应设计](adjust/tests/flex_batched.json)、[偏差抑制设计](adjust/tests/track_batched.json) 与 [反向方案](adjust/tests/mirror.json) 的偏移和哈希。

## 训练来源与顺序

优先使用已固定的模型核对原始结果。以下为历史数据处理与训练入口的调用关系，全部相对 `$VI`，仅供独立训练副本参考。训练副本要与冻结推理目录分开，保留空的输出目录和原数据清单。部分脚本按排他创建写入，已存在同名模型或配置时会拒绝写入。重新得到的权重摘要可能不同，不能替换原协议中的已评分版本。

| 阶段 | 入口及输入 |
| --- | --- |
| 准备三路标签 | `cache_demos.py`、`geo_simplify.py`、`project.py 4`、`pack_train.py`。需要 HDF5、Open3D 和基础运动学模块。用 `c++ -O3 -std=c++17 -fPIC -shared "$VI/raster.cpp" -o "$V/assets/raster.so"` 构建投影核 |
| 分割与独立评估 | `fit_seg.py "$V/models/seg01" 3200`，再以 `seg_full.py` 统计留出的 678 个时刻 |
| 交互数据 | `corpus.py teacher aux` 和 `more_clean.py` 读取空场地及 S02、S06 现有记录。辅助场景生成入口为 `aux_stage.py`、`aux_collect.py`。重用已有辅助渲染时无需再次启动仿真 |
| 干预对照 | `adapt.py dr`、`adapt.py joint --segment models/seg01/seg3200.pt`、`adapt.py aux --segment models/seg01/seg3200.pt --aux` 及 `feedback.py feedback`。均使用各自记录的配置与依赖 |
| 进度与前瞻 | `canonical_data.py`、`fit_latent.py latent`、`fit_observer.py`。循环对照另用 `fit_memory.py`。部署常数和各自模型索引见 [models](models/) |
| 推理和标定 | 已有完整冻结环境下的 CPU 导出入口为 `export_actor.py lead`。二维标定使用 [build_grid.py](spatial/scripts/build_grid.py) 并使 `$VI` 在 Python 模块路径内。相机网格、URDF 衍生参数及导出权重留在授权数据盘 |

[训练执行器](scripts/train_slot.py)只在已有本地 GPU 资源、数据盘和互斥锁的环境中工作。示范、标定、原始 HDF5、完整接触记录、网格、模型、视频及主机配置均不在当前检出中。
