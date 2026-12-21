# GRScenes v1-test · Genie02 编织篮交互测试

> **Phase 2 · Genie02 仿真**　[运行说明与实测记录](g2_navigation/phase2/README.md) · [S01 轨迹回放](g2_navigation/phase2/evidence/S01-results.html)。S01-T08 使用预设交互动作，完成到达停车，存在接触与碰撞。

用于联调场景加载、纯导航、篮子识别、抓取和搬运。所有可移动实例都使用同一种提手编织篮 `basket_woven`，每个场景有 O01、O02、O03 三个独立刚体。静态家具仍属于环境。跨场景可以共用一套抓取姿态，跟踪时仍需区分实例。

| 项目 | 测试版 |
| --- | --- |
| 基线 | [grscenes-interaction-benchmark-v1 @ 7abda1c3](https://github.com/zkj623/inter-nav-project/commit/7abda1c306bbbbdf134e572949c19af91e0c16ef) |
| 规模 | 10 个住宅场景，30 个篮子，100 个任务。每个场景 T01–T08 需要交互，T09、T10 为纯导航 |
| 最少搬移数 | 0 个有 20 项，1 个有 68 项，2 个有 10 项，3 个有 2 项。仅在指定的初始与放置位组合中计数 |
| 物理参数 | 篮子约 0.415 × 0.395 × 0.432 m，质量 1 kg，静摩擦 1.0，动摩擦 0.9。环境 1.20 倍，Genie02 和篮子均为原尺寸 |
| 任务变化 | 保留所有 ID、类别、目标、起始朝向与最少搬移数。S06-T04 起点沿 −Y 后移 0.21 m 至 (−5.64, −0.75)，避免与换大后的 O03 过近。其余 99 个起点不变 |
| 布局变化 | 初始中心仅调整 S03/O01、S06/O02、S06/O03、S07/O01，最大 0.12 m。根据通道重新选择篮子朝向和移开后的候选位置 |

## 1. 使用现成运行包

在服务器上打开运行目录中的 `index.html` 即可离线看图。代码目录和运行目录分开存放。切换到本分支后，也可以从仓库根目录进入 `research/benchmarks/interactive_nav_v02` 执行下列命令。

```bash
cd /data20t/embodied/zkj/grscenes-interaction-benchmark-v1-test-20261221/research/benchmarks/interactive_nav_v02
PY=/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python
RT=/data20t/embodied/zkj/grscenes-benchmark-v1-test-basket-woven-20261221/runtime
"$PY" g2_navigation/run_v1_test.py --list
"$PY" g2_navigation/run_v1_test.py S01-T10 --runtime "$RT" --check
OUT="$HOME/basket-trials/$(date +%Y%m%d-%H%M%S)"
"$PY" -u g2_navigation/run_v1_test.py S01-T10 --runtime "$RT" --gpu 1 --out "$OUT/S01-T10"
```

纯导航入口沿用 [Genie02 RSI-Nav](https://github.com/zkj623/inter-nav-project/tree/3f68ee7f066e681ebec0b1878842189b26abf48e) 的 Voronoi 规划、同步射线建图和轮关节驱动，只接受 20 个对照任务。原版和测试版的 SHA-256 校验独立。使用 GPU 0–4，每次指定新目录。默认 180 仿真秒，关闭录像，查看 `prepare.log`、`run.log`、`result.json`、`trajectory.json` 和 `navigation-audit.json`。到达要求距离 ≤0.5 m、线速度 <0.03 m/s、角速度 <0.05 rad/s，仿真 2 秒后连续 10 个控制样点满足条件。

运行依赖服务器上的 Isaac Sim 4.2 环境、独立检出的 `phase1-quadruped-v-final`（`--rsi /data20t/embodied/zkj/rsi-nav-private-migration-20261113`，提交 `aad62d74`）和 Genie02 模型（`--model /data20t/embodied/zkj/inter-nav-results/g2-migration-20261111`）。外部 GRScenes 底层场景和模型二进制文件需保留在服务器，见仓库的 `NOTICE.md`。

## 2. 接入交互框架

建议先用 S01-T10 验证底盘与建图，再用 **S01-T08** 测单篮。后者参考路长约 5.16 m，几何上仅需移开 O03。最后可用 S01-T01 测多次交互。

运行包中的 `starter_tasks.csv` 提供 24 个单篮联调候选。筛选时要求参考抓取底盘中心与静态障碍的栅格距离至少 0.48 m，且沿抓取方向后退 0.18 m 的接近点与起点在初始名义栅格中四连通。它只用于离线选题，未检验机械臂扫掠空间和最后一段进近。未入选的任务仍可尝试其他姿态或从另一侧接近。

- 用 `$RT/S01/physics_only.usdc` 启动初始物理场景，带视觉的版本为 `scene.usda`。从 `episodes.json` 读取起点、朝向、终点与容差。篮子路径为 `/World/Objects/O01` 至 `O03`。运行时用场景 ID 和实例 ID 配对，三个实例共享相同的 `asset_id`。
- `physics_parked.usdc` 和 `cleared_scene.usda` 仅表示全部移开后的参考状态。栅格、参考路线、物体坐标、`parking_position_m` 和 `optimistic_relocation_subset` 供离线检查。后一个字段使用从 0 开始的对象数组下标。闭环运行需用实际观测决定搬哪个篮子、放在哪里。
- 当前纯导航入口没有抓取控制器。联调时可读取仓库 `basket_test/grasp_seed.json` 的 `plan`，其中有双臂上方抓取的 `q_pre`、`q_grasp`、`q_close`、`q_lift` 和夹爪配置。先等篮子落稳，再根据测得的中心与朝向计算接近位。落地高度、全身避碰、夹爪接触、搬运和释放仍需在运行时检查。

```bash
# S01-T08 的 O03 初始标称位姿示例，输入为 x、y（米）和 yaw（弧度）
"$PY" basket_grasp.py -0.18 -2.22 1.5707963267948966
# 对应底盘候选约为 (-0.7625, -2.22, 0)
```

参考抓取来自服务器 `inter-nav-results/g2-migration-20261111/strategy15_validated_plans/basket_woven.json` 的候选 0。独立 Isaac Sim 实验采用理想化关节驱动和重力补偿，未固定底盘，未连接物体。3 次重复均完成提起并保持 3 秒，保持阶段最小抬升约 0.195 m。这里提供初始姿态参考，尚未验证 30 个位置的实际抓取、带载移动、放置或 80 个交互任务的闭环成功率。

## 3. 重建与验证

使用独立新目录。重建脚本验证 v1 源输入哈希，按固定布局重写四种 USD 层、对象元数据、评估栅格与参考路径。外部资产引用为相对路径，移动目录时需保持相对关系。对照当前冻结版时应在与现有 runtime 相同的目录深度重建。

```bash
SRC=/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220
MODEL=/data20t/embodied/zkj/inter-nav-results/g2-migration-20261111
EVAL=/data20t/embodied/zkj/priority-rsi-feedback-20261207/harness/evaluation/evaluator.py
NEW=/data20t/embodied/zkj/basket-rebuild-$(date +%s)/runtime
"$PY" basket_v1.py build --source "$SRC" --model "$MODEL" --out "$NEW"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -u basket_settle.py "$NEW" --gpu 1
"$PY" basket_v1.py freeze --out "$NEW" --evaluator "$EVAL"
"$PY" verify_basket.py "$NEW" "$SRC"
```

- 每个场景穷举 8 种摆放组合。交互任务在半径 0.25 m 的乐观栅格上，原可达域与目标距离大于 0.5 m。移开后半径 0.36 m 的名义栅格上有路。纯导航初始最短路与移除新增篮子后的最短路等长。所有参考路径至少 5 m，起终点均检查 0.44 m 净空。
- 初始和全部移开两种状态各运行 240 步，步长 1/120 秒。每个篮子要求横向漂移 <2.5 cm，下降 1–30 mm，末步速度 <0.1 m/s，倾角 <5°。完整数据见运行包的 `physics_validation.json` 和 `geometry_validation.json`。
- `manifest.json` 使用评估器默认 seed 0，S01–S06、S07–S08、S09–S10 分别用于训练、验证和留出测试。使用本测试版清单单独统计，勿混用多物体 v1 的任务哈希或成绩。运行包 `protocol.json` 和 `runtime_files_sha256.json` 提供版本与文件校验信息。
