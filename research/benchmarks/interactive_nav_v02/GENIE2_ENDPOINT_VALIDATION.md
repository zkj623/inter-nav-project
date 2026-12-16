# Genie2 起终点物理验证

本验证针对 `grscenes-benchmark-multiobject-s120-adjusted-runtime`，用于检查真实尺寸 Genie2 的初始化、原地转向和终点停车空间。它不取代完整导航与搬运评测，也不修改冻结任务。

## 检查内容

- `start_hold_turn`：初始物体布局，按任务给定起点和朝向静置 5 秒，再轮驱转向 90°并停住。
- `goal_hold`：在目标中心按参考路径末端朝向静置 5 秒；交互任务使用冻结的物体停放布局。
- `goal_approach`：从目标外 0.75 m 处轮驱驶入，完成近中心停车诊断。目标误差 0.1 m 是附加诊断要求；任务原定到达容差仍为 0.5 m。
- 官方范围补测：对近中心诊断未通过的任务，从几何筛查后的入口驶入 0.5 m 到达范围，并在约 0.45 m 处制动。入口选择额外参考低矮障碍物诊断。
- 独立初始化复核：所有静置初始化未通过的点，以及 S04-T07 等重置回归案例，另启进程并完整重置物理世界。

每项试验重置机器人及物体，记录 120 Hz 物理过程、10 Hz 状态采样及真实 PhysX 接触；试验过程中不瞬移基座。静置、转向、停车均检查倾角、关节保持误差、异常接触和最终速度。低矮结构的栅格投影只用于诊断，不能直接视作三维碰撞距离。

## 运行顺序

代码在 `g2_navigation/`，使用具有 Isaac Sim、pxr 和现有 Genie2 准备依赖的 Python。输入包括冻结 runtime、通过原 `prepare_g2_runtime.py` 准备的 template、以及 `g2-migration-20261111` model 目录。

```bash
python run_genie2_endpoint_suite.py --runtime "$RUNTIME" --template "$TEMPLATE" --model "$MODEL" --out "$OUT"
python run_genie2_endpoint_followups.py --runtime "$RUNTIME" --template "$TEMPLATE" --model "$MODEL" --out "$OUT"
python finalize_genie2_validation.py --out "$OUT"
python plot_genie2_validation.py --out "$OUT" --template "$TEMPLATE"
```

主测试使用物理 GPU 0、2、3，补测使用 0、2；S10 主测试在其他场景主测试结束后运行。禁止使用 GPU 5、6、7。每条结果绑定检查器源码 SHA-256 和对应 episodes.json SHA-256。变更检查器后须使用新的输出目录，官方范围补测还校验基础检查器的固定哈希。不得覆盖旧证据并混算。

主测试共 100 个任务 × 3 项检查。未找到经过筛查的直线入口会产生明确的未验证记录，不会虚构物理测量，也不能据此排除曲线入口。`summarize_genie2_endpoints.py --out "$OUT" --partial` 可查看进度；正式汇总要求全部 300 条记录及冻结 runtime 全部文件哈希一致。

## 输出及解释

- `REPORT.md`：结果、判据、限制、异常项目及补测结论。
- `summary.json`、`all_checks.csv`、`failed_checks.csv`：可检索结果。
- `checks/`：主测试原始状态及接触证据。
- `goal-region/`：官方到达范围补测。
- `confirmations/`：独立完整重置复核。
- `validation-protocol.json`、`followup-protocol.json`：输入路径、检查器哈希及测试范围。
- `endpoint-results.png`、`initialization-anomalies.png`：结果总览及异常实测曲线。

`passed` 使用保守的无异常接触判据；失败原因须结合接触对象、冲量、姿态和漂移理解。中心静置失败不代表整个目标区域无可用停车位置。局部安全到达覆盖率不等于完整任务成功率。

2026-12-16 证据目录：`/data20t/embodied/zkj/grscenes-s120-genie2-endpoint-validation-20261216-verified`。最终数值以该目录正式报告为准。

重置修正：Isaac Sim 4.2 的 RigidPrimView.initialize 会覆盖此前设置的默认位姿。因此检查器在每次 World.reset 之后显式恢复所有物体，并校验位置、朝向误差；异常位姿后执行完整物理重置。旧批次仅作故障诊断，不进入最终统计。

本次在 S01–S08 主测试完成后，以 --early-gpu 2 提前运行已完成场景的补测；该 GPU 当时已空闲。剩余补测在全部主测试结束后执行，已有且源码哈希一致的结果只校验、不重复计算。
