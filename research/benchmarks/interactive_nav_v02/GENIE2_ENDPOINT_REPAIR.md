# Genie2 起终点位置修订

本修订从多物体、静态环境 1.20× 的冻结数据创建独立版本，修正实测出现接触、倾斜、转向失败或无法停稳的起终点。机器人和交互物体不缩放，物体布局不变，原冻结目录不覆盖。

最终坐标、统计和物理结果见 `endpoint_repair_review/`。局部起终点检查不代表完整导航和搬运成功率。新的任务坐标与参考路线对应新的 manifest，不能混用旧版本任务哈希。

本版最终调整 **31 个任务、41 个起终点**；100 个任务的 300 项检查全部通过，最大倾角 2.6753°，无失稳中止。

正式 runtime：`/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-endpoints-validated-runtime`。

完整物理证据：`/data20t/embodied/zkj/grscenes-s120-endpoints-validated-evidence-20261216`。

## 修改原则

- 优先在原初始连通区域内寻找较近位置；候选中心对保守筛选图保留 0.50 m 间距，终点筛查 0.75 m 直线入口。
- 筛选图补充低矮障碍、真实非支撑接触点、失败的局部运动位置，以及 4–15 mm 高碰撞表面的边缘。它只用于选点，不改变官方评估栅格、机器人半径或成功容差。
- S10-T09 最终采用更大的候选余量：`--center-clearance 0.55 --entrance-margin 0.12`。对应筛查图中的起/终点中心间距为 0.57/0.69 m，末段碰撞外形间距为约 0.121 m；这些是栅格筛查值，最终结论同时经过真实物理测试。
- S08-T09 在原区域的候选搜索中未找到同时满足安全空间与最短 5 m 路长的组合，故移至同场景另一可通行区域；仍保持无需交互的最优对照任务。
- S09-T05 的安全终点不再支持原长程分层，故与 S09-T02 交换中/长程分层；每场景交互任务仍为短/中/长 3/3/2。
- 独立重算最短参考路径，不允许对角穿角。验证 80 个交互任务在不搬物时仍无法进入官方 0.5 m 目标区域、搬物后可达，20 个对照任务保持不交互的最优路径；路长、多样性、交互物体覆盖和端点复用约束不降低。

## 工具和复现流程

使用服务器 Isaac Sim Python：

```bash
PY=/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python
```

1. `repair_robot_endpoints.py --source SOURCE --evidence EVIDENCE --objects OBJECTS --template TEMPLATE --out NEW_LAYOUTS` 根据已有完整起终点实测记录生成候选。可用 `--scene Sxx` 按场景迭代；`--contact-screen` 额外排除已发生异常接触或推进超时的局部位置。
2. `extract_low_surface_edges.py --runtime SOURCE --out EDGE_MAPS --scene Sxx` 提取低于原 1.5 cm 诊断带的表面边缘。将 `--edge-maps EDGE_MAPS` 传给选点工具；S08-T09 的修订另启用 `--allow-control-region-change`。
3. `materialize_endpoint_repair.py --source SOURCE --layouts NEW_LAYOUTS --out NEW_RUNTIME --objects OBJECTS --evaluator EVALUATOR` 在全新目录构建、独立审计、刷新可视化与 manifest。脚本拒绝覆盖已有目录，并逐字节检查所有 USD 场景及物体定义没有变化。
4. 使用 `g2_navigation/check_genie2_endpoints.py` 重跑修改场景的全部 10 个任务、3 类测试。完整套件由 `run_genie2_endpoint_suite.py` 运行。只使用 GPU 0–4，本次实际使用 0、1、2、3，禁止 5、6、7。GPU `N` 的环境变量为 `CUDA_VISIBLE_DEVICES=0,...,N`，并显式传 `--gpu N`。
5. `assemble_endpoint_evidence.py` 只按完整场景汇总证据；复用前必须逐字节匹配 episodes、评估栅格、4 个 USD 场景及物理资产，核验脚本和输入哈希。不能从多轮中挑选个别通过记录掩盖失败。
6. `certify_endpoint_runtime.py` 仅在 300 项全部通过后生成最终目录，刷新地图、展示数据、坐标表和证据索引。再将原始记录关联到最终目录并运行 `finalize_endpoint_repair.py` 生成复测报告。

物理测试输入冻结后不编辑任务 JSON。`episodes.json` 的 `physical_validation_pending` 保留其生成时的历史状态，以保持与实测记录中的输入 SHA 一致；最终状态由根目录 `protocol.json` 和 `endpoint_physics_validation.json` 指定。完整导航和搬运的 `robot_rollout_validated` 仍为 false。

## 实测范围

使用原 Genie2 碰撞体、质量、关节配置和轮驱。每项试验前在 `World.reset` 后显式恢复机器人和交互物体，并检查误差；开始计时后不传送机器人基座。发生失稳后执行完整物理重置。

起点静置 5 秒并转向 90°；终点静置 5 秒；从 0.75 m 入口驶入并停在中心 0.1 m 内。倾角、关节保持误差、漂移、停车速度与非支撑接触阈值均沿用之前的实测脚本。官方到达容差仍为 0.5 m，0.1 m 仅为更严格的局部停车诊断。

之前的失败记录保留在服务器各轮验证目录，最终包另外保留修订中失败项及其来源。未改动场景的物体初始/停放落地证据通过相同 USD 哈希复用。
