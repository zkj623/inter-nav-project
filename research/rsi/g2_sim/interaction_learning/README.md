# Genie02 双臂交互行为学习

本分支从 [genie2-rsi 的 ba37255](https://github.com/zkj623/inter-nav-project/commit/ba37255c4d3f396e853c6ddea418d4a7cbca90e4) 整理，补入截至 2026-12-21 的独立实验。开发目标是让 Genie02 在底盘就位后，依据三路相机和关节状态完成双臂抓取、抬升与保持。

**编织篮先从 ACT 的 `wb19c` 开始。** 同一权重在相同 36 个摆位上两次完整成功 26 个。多物体可看双篮 ACT 的 `j180` 和 π0.5 的 `regular240_relative_v1`。各组物体、起始姿态和验收协议有差异，结果不能直接排名。

- [实验记录与权重索引](RESULTS.md) 包含训练数据、原始摆位、复测、失败类型与已知限制。
- [训练入口](launch.py) 读取 [配置](records/configs) 和 [冻结数据清单](records/datasets)，每次创建独立目录。训练器源文件按实验版本保留在 [ACT](act) 与 [π0.5](pi05)。
- [导航与仿真](https://github.com/zkj623/inter-nav-project/tree/phase2-genie2-sim-v1) 和 [统一编织篮 benchmark](https://github.com/zkj623/inter-nav-project/tree/grscenes-interaction-benchmark-v1-test) 单独维护。已有 S01 脚本使用已知物体位置和规划控制。这里的模型尚未接入导航闭环，抓取结果只覆盖固定底盘实验。

## 1. 在训练服务器上检查

在能访问 `/data20t/embodied` 的服务器运行。仓库记录实验源码、数据清单、统计量、配置和评测摘要。HDF5、训练环境、预训练模型、checkpoint 与视频保留在服务器。普通 clone 可查阅记录，离线运行需要相应挂载和依赖。

```bash
git clone --single-branch -b phase2-genie2-interaction-learning-v1 git@github.com:zkj623/inter-nav-project.git g2-learning
cd g2-learning/research/rsi/g2_sim/interaction_learning
PY=/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python
"$PY" launch.py --help
"$PY" launch.py wb19c --deep
"$PY" launch.py regular240_relative_v1
"$PY" smoke_cpu.py
```

无模式参数时只检查依赖路径、缓存可读性及划分。`--deep` 会逐轨迹检查 HDF5 维度、首帧有限值及适用的阶段和任务映射。它不做全帧质量判定。`smoke_cpu.py` 校验 ACT 权重摘要，加载真实验证帧并检查输出。另有两项独立检查。

```bash
"$PY" verify.py       # 临时目录内构造全部训练命令、导入训练器并测试卡号限制
"$PY" check_pi05.py   # 顺序读取约 5 GB 的参数并核验两次评估中的 SHA-256
```

## 2. 准备或启动实验

先用 `--prepare` 检查生成的 `argv.json`。以下目录均需尚未存在。在同一会话中使用上面的 PY 变量。

```bash
WORK=/data20t/embodied/zkj/interaction-runs/$USER/$(date +%Y%m%d-%H%M%S)
"$PY" launch.py wb19c --prepare "$WORK/preview"
cat "$WORK/preview/argv.json"
```

只有 `--train` 才会启动训练。下面各行是独立示例，按可用资源选一项运行。卡号为服务器物理编号，入口只接受 0–4，禁止 5、6、7。Regular240 需要四张卡，其他配置使用单卡。训练前自行核对调度分配，启动器不抢占设备。

```bash
"$PY" launch.py wb19c --train "$WORK/woven" --gpus 0
"$PY" launch.py j180 --train "$WORK/joint" --gpus 1
"$PY" launch.py wb21ftm --train "$WORK/weighted" --gpus 2
"$PY" launch.py regular240_relative_v1 --train "$WORK/pi240" --gpus 0,1,2,3
"$PY" launch.py pilot3_expanded_correction_v1 --train "$WORK/pi3" --gpus 4
```

- ACT 产物在 `<目录>/runs/<run>/`。编织篮微调沿用 C 的统计量和 65k 权重，重新初始化优化器。
- π0.5 产物在 `<目录>/checkpoints/g2_pi05_lora/<run>/<零基步号>/`。保留同目录树下生成的 `pi05_*_scope.json` 以便反归一化。只加载上阶段参数时不会恢复优化器或历史采样状态。Regular240 历史上分段延长训练，当前入口按最终配置从头训练，结果可能不同。
- Pilot3 的后两段默认引用服务器临时参数。重新跑上游时可附加 `--init-params "$WORK/pi3/checkpoints/g2_pi05_lora/pilot3_expanded_correction_v1/31999/params"` 给 `pilot3_phasebalanced_v1`，再将后者的 `11999/params` 传给 `pilot3_relabel_phase_v1`。
- 入口复制训练源码和元数据，链接已有 vendor、基础权重及必要的初始 checkpoint。训练输出目录必须是新的，两个模式使用不同目录。使用可信的本地 checkpoint。调试时改工作分支中的训练源码，保留历史清单和评估记录以便对照。
- [上游版本与 ACT 补丁](../iterations/20261125_multitask_policy) 与服务器匹配，ACT 为 `742c753` 加 `act_local.patch`，openpi 为 `215abfb`。ACT 使用 Isaac Lab Python 和本地 ResNet18 缓存，π0.5 使用服务器 openpi 的独立虚拟环境和 tokenizer 缓存。旧 [采集记录](../iterations/20261126_regular240/sources/prepare_regular240.py)、[力反馈记录](../iterations/20261125_progress_policy) 和 [归档](archive) 仅供追溯，部分脚本固定了旧输出路径，避免直接启动。

## 3. 与导航侧对接

1. 先复核底盘相对篮子的位置、朝向、头部与腰腿姿态、双臂初值和相机外参。保持底盘静止，从训练对应的接近姿态发起抓取。确认物体是 `basket_woven`，不要套用矩形篮的统计量。
2. 每次按 `head_front, wrist_left, wrist_right` 顺序提供 3 张 224×224 RGB uint8 图、16 维实测 qpos 和 asset 名。参考 [ACT 服务](act/woven/act_policy_server.py) 与 [π0.5 服务](pi05/pi05_focus_policy_server.py)。服务端按本地目录限制加载路径，推理时使用对应训练输出目录里的服务和归一化参数。
3. ACT 使用任务编号和按物体统计量，输出绝对目标。π0.5 以文本指定物体，前 14 维相对本块起始 qpos，最后两维夹爪为绝对值。服务已恢复绝对目标，执行端不能再叠加 qpos。ACT 力反馈版额外需要四指因果接触力与时间。
4. 主线一次预测 50 步，20 Hz，编织篮 C 每次执行前 10 步后重新观测。先在固定底盘上复核抓取与保持，再分别验证搬运、释放、退出交互和恢复导航。记录策略 SHA、随机种子、实际执行步数、接触、抬升、倾角和关节跟踪误差。单独统计整任务成功率。

## 4. 本次验证范围

2026-12-21 在服务器上完成了 12 组配置的临时目录准备、9 个训练器的 CPU 导入和命令行检查，以及 9 份数据清单的深度检查。ACT C 已用验证轨迹 `basket_woven_genwide_p2001` 的首帧生成有限的 50×16 动作块。π0.5 末轮持久化参数摘要与两组评估的记录一致。本次未启动 GPU 训练、π0.5 前向推理或新的物理仿真。
