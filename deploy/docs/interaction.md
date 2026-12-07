# 真机推箱交互

现场可在一次普通点导航中查看认箱、推移和到站结果。[三站连续验收](../README.md#三站连续验收)

deploy 复用仿真的完整流程：在线探索/导航 → 比较绕行与推移 → 接近并对齐 → 推开箱体 → 退出接触 → 用新扫描确认通道 → 继续原目标并停稳。

真机按登记尺寸从 MID-360S 点云估计箱体位姿。真机通过 SportClient 执行机身速度；仿真的 loco 权重不在真机中加载。默认箱体底面 37 × 47 cm，高 45 cm。导航使用登记的箱底尺寸规划站位和推向，并用里程计核对机身行程。箱体深度取自所选箱型 YAML。推箱速度和额外行程在 `configs/interaction.yaml` 中设置。

## 模块与数据流

| 模块 | 输入 | 输出 / 调用对象 |
|---|---|---|
| `robot/sensors.py`、`ExperimentFrame` | ROS 点云、odom | 本轮 experiment 坐标下的 Snapshot |
| `perception/box_fitting.py` | 当前扫描、登记长宽高 | 实测箱面、位姿、残差、边界证据 |
| `perception/registered_boxes.py` | Snapshot、登记区域 | 新鲜 BoxState、登记来源权限、截止时间 |
| `interaction/config.py` | `configs/interaction.yaml` 与所选的箱型 YAML | 校验后的 provider、SDK profile 和 writer 上限 |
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

程序会在当前雷达视野里识别已登记的纸箱，默认底面为 37 × 47 cm，高 45 cm。两段独立扫描确认箱位，静止时每段最多积累 3 秒。地图保留最近确认的箱位和朝向。已确认且还没推过的箱子暂时离开视野时，Go2 直接用这个位姿对齐和起推。当前点云用于检查机身、箱体和刹停所需的空间。[当前箱型](../configs/box.yaml)

推面选择由 `first_push_face` 决定。默认 `auto`：在四个实测箱面中比较站位、推向和行程。`upper_short_end` 固定优先短端面：短端推移只要求横穿起点到目标的路线方向，两端任选，不绑定场地坐标朝向；连续数个决策周期没有可达短端站位时自动降级为 `auto`（事件 `upper_short_end_fallback`），此后沿用全箱面选择。登记的 `search_region` 可以填坐标矩形，也可以填 `visible_scan`（雷达当前视野）或 `near_robot`（起点周围 3 m），无需按箱子摆位手工收窄。

## 从探索到推箱

已观测地面有路时，Go2 沿路前往目标。目标暂时不可达时，Go2 寻找新的观测点，并检查登记箱体是否挡住目标路线或探索通道。推开能打通通道时，规划器比较可到达的箱面、推向和可用行程。为探索推箱时，事件 `push_to_open_frontier` 保存新观测点 `frontier_xy` 和原目标 `goal_xy`。

机器人到箱边后停稳，用实测机身位姿和已确认的箱位计算机头沿当前朝向的落点。对齐转向的角速度请求为 0.60–0.90 rad/s，临近目标角时提前刹停。转向瞄准 6° 以内，停稳后允许偏离选定推向 7°。箱边从静止侧移时，先检查 45 cm/s 的起步指令，空间不足时再检查 35 cm/s，后续最高 55 cm/s。每条横移最多保持 0.16 秒，新里程计可连续续发，运动进程在避障点云到期时归零。横移只用附近已知地图和最新障碍回波检查刹停空间，完成后恢复完整建图。停稳后的到位容差为 3 cm，长短两种箱面都要求预计接触点偏离面中心最多 8 cm。

转向停滞或超时会先停车并重新选择站位，终端显示目标角、实测角和剩余误差。转向通过后，终端会提示是否采用地图中最后确认的箱位。进入停稳对齐检查后，本次对齐固定使用同一份箱位。若预计落点超限，Go2 会向合格范围内补侧移，每步停稳后检查机身是否到位。在同一个站位最多补正三次。继续补正要求上一步至少横移 1 cm，落点偏差也至少减小 1 cm，并通过下一步的净空检查。落点通过后直接起推。推过箱子后清除旧箱位，再次推箱前需要重新定位箱体。

默认按推向取箱体深度，加上 `direct_push.extra_push_m`（5 cm）作为规划和执行共用的行程。正对 37 cm 宽的面时推 52 cm，正对 47 cm 宽的面时推 42 cm。默认自动选面时，如果多推 5 cm 的方案不可行，还会检查只推一个箱体深度能否打开通路。接近时里程计累计机头向箱面走过的距离，走完间隙或用完接近预算后开始直推。直推指令的持续时间等于计划行程除以请求速度。按当前 60 cm/s，两种推面的指令分别持续约 0.87 秒和 0.70 秒，到时归零。[推箱配置](../configs/interaction.yaml)

录制中的 `push_speed_sent` 记录第一条前进指令，`timed_push_stroke_started` 表示里程计已走完箱前间隙，`timed_push_approach_timeout` 记录截止前未走完的距离。`timed_push_elapsed` 的 `stroke_elapsed_s` 和 `forward_travel_m` 分别记录控制器测得的直推时长与接近加直推的机身行程。箱体实际位移要对照推前、推后的箱位或现场标记。定时接近和直推期间不用箱体跟踪、建图或点云障碍判定。里程计有效期、指令看门狗、机身失稳和遥控接管仍受检查。到达设定时间后，运动进程将前进速度归零。

机身停稳并收到运动进程回执后，程序用停车后的新扫描更新通道。正式任务只在推后仍处于膨胀区时优先沿来路后退。确认后方有机身和刹停空间后，每段最多退 20 cm，停稳并收到新点云后再决定是否继续。退到开始接近箱面时的实测站位就停止后退。后路受阻时停车重扫，改找其他出口。离开膨胀区后继续原目标。新箱位仍挡路时可以再次推。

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
