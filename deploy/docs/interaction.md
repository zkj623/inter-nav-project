# 真机推箱交互

现场可在一次普通点导航中查看认箱、推移和到站结果。[三站连续验收](../README.md#三站连续验收)

deploy 复用仿真的完整流程：在线探索/导航 → 比较绕行与推移 → 接近并对齐 → 推开箱体 → 退出接触 → 用新扫描确认通道 → 继续原目标并停稳。

真机按登记尺寸从 MID-360S 点云估计箱体位姿。真机通过 SportClient 执行机身速度；仿真的 loco 权重不在真机中加载。已登记的 30 × 80 × 30 cm 箱体使用标称机头尺寸，里程计用于核对初始间隙和机身行程。常规行程约 53 cm，接近速度最高 35 cm/s，顶箱目标速度为 50 cm/s。自动选面时可按净空选择更短的行程，并使用较低的速度。

## 模块与数据流

| 模块 | 输入 | 输出 / 调用对象 |
|---|---|---|
| `robot/sensors.py`、`ExperimentFrame` | ROS 点云、odom | 本轮 experiment 坐标下的 Snapshot |
| `perception/box_fitting.py` | 当前扫描、登记长宽高 | 实测箱面、位姿、残差、边界证据 |
| `perception/registered_boxes.py` | Snapshot、登记区域 | 新鲜 BoxState、登记来源权限、截止时间 |
| `interaction/config.py` | `configs/interaction.yaml` | 校验后的 provider、SDK profile 和 writer 上限 |
| `app/tasks.py` | 同一 Snapshot 与 provider 输出 | 调用 `NavigationEngine`，管理开始/暂停/继续 |
| `app/navigation.py` | 实测地图、箱体、目标 | 原 `OnlineGoalSelector / SidePushPlanner / PushAsideSkill` 的决策和速度 |
| 共享 `push_aside_skill.py` / `push_aside_backend.py` | 规划、观测与显式注入的执行后端 | 唯一推箱状态机；默认后端保持仿真控制方式 |
| `interaction/profile.py` | 完整实测参数 | 仅供 deploy 使用的 SDK 参数；没有隐式默认标定值 |
| `interaction/skill_backend.py` | SDK 参数、登记许可、真实观测 | `create_push_skill()` 为共享技能注入 `SdkPushBackend` |
| `interaction/motion.py` | 实测运动响应与当前碰撞地图 | SDK 对齐、转向、退让原语及导航恢复适配；只返回速度请求 |
| `interaction/box_motion.py` | 登记尺寸、实测位姿、独立源扫描 | 箱体平移/旋转停稳依据，供通道证书核验 |
| `interaction/collision.py` | 未被箱体图层屏蔽的扫描证据 | 接触时的非目标障碍、未知区及箱体停止空间检查 |
| `interaction/execution.py` | 技能阶段、箱体有效期 | 不可续期的技能/接触截止时间及执行代次 |
| `app/controller.py` → `robot/motion.py` | 速度和交互约束 | 单个独立 writer 调用 SportClient，超时/接管锁止 |
| Session → view / record | 同一观测和阶段信息 | 地图、箱体诊断、请求/确认、停止与通道证据 |

在线由 `app/observations.py` 的独立线程持续采集、转换坐标并更新箱体跟踪；导航主线程只读取固定的观测/证据对。登记跟踪在观测线程内同步完成，回放使用同一拟合器，不再依赖导航轮询来推进身份关联。拟合本身过慢、真实断流或遮挡仍会触发原有过期与身份失效检查。

地图原始射线证据只计算一次，接触检查复用这些证据，不修改导航图来制造通路。耗时的准备位置和通道规划仍走停稳后规划流程；计算期间感知与记录继续运行，地图和技能始终由导航主线程管理。恢复前以新观测重新检查，不能直接发送阻塞计算前生成的速度。

共享模块不导入 deploy，也不判断 `is_sdk`。仿真直接构造 `PushAsideSkill` 时使用原有默认后端；deploy 在自己的工厂中选择 SDK 后端并绑定实测几何。后端不直接发送机器人命令，所有请求仍经过 controller 和独立 writer。接口边界与调用约定见 [interaction 模块说明](../interaction/README.md)。

## 现场运行

在 Orin 的 `deploy` 目录运行 `python run.py`。等终端显示建图就绪后，按 `n` 输入相对起点的目标。箱子可在探索途中进入视野。地图随实测回波扩展，建图和认箱使用相对地面 −0.11 至 1.99 m 的点云，二维避障使用离地 5–50 cm 的回波。

程序会在当前雷达视野里识别已登记的纸箱，底面为 30 × 80 cm，高 30 cm。两段独立扫描确认箱位，静止时每段最多积累 3 秒。地图保留最近确认的箱号和位置。接触前还要取得当前箱面的几何证据并检查机身、箱体的移动空间。[箱体登记](../configs/interaction.yaml)

## 从探索到推箱

已观测地面有路时，Go2 沿路前往目标。目标暂时不可达时，Go2 寻找新的观测点，并检查登记箱体是否挡住目标路线或探索通道。推开能打通通道时，规划器比较可到达的箱面、推向和可用行程。为探索推箱时，事件 `push_to_open_frontier` 保存新观测点 `frontier_xy` 和原目标 `goal_xy`。

机器人到箱边后停稳，用新扫描检查机头沿当前朝向会碰到哪里。转向目标误差为 6°，停稳后允许偏离选定推向 7°。预计接触点到箱面侧边至少留 3 cm，即 30 cm 短面可偏心 12 cm，80 cm 长面可偏心 37 cm。下部机头能接触箱面、直行有空间时，就从当前站姿推。侧移受墙阻挡时先停稳复核，仍够不到箱面就重新选站位或推面。

起推时按实测朝向复核机身、箱体和刹停所需空间。接近时最高请求 35 cm/s，里程计确认走完机头到箱面的间隙后，推进最高请求 50 cm/s。末端空间受限时，按剩余可用距离降速，也可以缩短约 53 cm 的常规行程。终端会分别显示起步请求、计划推距和里程计到达箱面的时刻。机身停稳并取得停车回执后，程序用新扫描更新箱位和通道，继续前往原目标。箱子仍挡路时可以再次推。[机身与接触参数](../configs/go2_first_push.yaml)

录制中的 `push_speed_sent` 表示第一条向前的推箱指令已发出，`timed_push_elapsed.forward_travel_m` 记录机身行程。核对箱体实际位移时，要比较推前、推后的箱位或现场标记。地图上的多帧观测有效期为 0.35 秒，接触控制使用的当前扫描有效期为 0.38 秒。

## 回放和记录

对实际录制目录运行同一跟踪器，不连接 SDK：

```bash
python run.py --replay /实际记录目录 --output ../results/deploy/interaction-replay
```

带导航决策的回放可附加 `--task navigate --goal X Y`。回放只能分析记录中的观测与决策，不会模拟新指令引起的箱体运动，不能当作物理成功证据。回放使用当前配置；复现实验时应使用该次保存的登记尺寸、区域和 profile。

新记录的 `observations.jsonl` 来自独立采集通道，目标频率默认 10 Hz；`frames/` 是最多约 5 Hz 的显示证据，二者不要求一一对应。`run_summary.json` 的 `missing_observations` 和 `last_observation` 分别记录原始观测缺失及最终游标。`observation_stream_complete` 检查已发布的观测是否收齐，`recording_complete` 还检查显示与事件是否完整；这些字段不证明 ROS 上游从未丢帧。旧版本中因显示降频未保存的扫描无法补回，不能据此认定实时箱体身份曾经丢失。

推移完成后的回放也会等待停稳：记录必须包含完成后的新扫描，以及连续、新鲜的完整机身线速度和角速度。证据不足时以 `interaction_stop_handoff_required` 结束，不推进后续导航；通过时记录 `recorded_stop_handoff`，不会伪造 SDK 停稳回执。

| 记录字段 / 事件 | 用途 |
|---|---|
| `perception_result` | 身份、实测位姿、可见面、边缘射线、误差、登记来源及源时间 |
| `decision`、技能状态转换 | 为什么绕行/推移、准备与实际执行阶段 |
| `interaction_command` | 目标几何截止、固定技能预算、执行代次和速度限制 |
| `command_requested / command_accepted` | 请求与 writer 接收；均不替代实测运动 |
| `planning_hold_* / motion_state` | 停稳后重规划，以及技能完成后恢复导航的交接 |
| `recorded_stop_handoff` | 仅用于回放的录制停稳证据，未向机器人发送命令 |
| `task_result` 中的 `skill_reports` | 实测推移量、通道证书、profile 和成功/失败原因 |

原始 LiDAR/odom/IMU 问题仍按 [sensor_check.md](sensor_check.md) 录制 ROS bag。
