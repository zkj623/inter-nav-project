# Genie2 起终点物理实测报告

测试日期：2026-12-16。
冻结 benchmark：`/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-adjusted-runtime`。

## 结果

100 个任务共完成 300 项检查，其中 294 项包含实际物理测量。

| 检查 | 通过 / 完成 |
|---|---:|
| 起点前 5 秒静置初始化 | 93 / 100 |
| 起点静置并实转 90°、停住 | 85 / 100 |
| 目标点静置 5 秒 | 91 / 100 |
| 从终点前 0.75 m 驶入并安全刹停至中心 0.1 m 内 | 80 / 100 |
| 末段试验中观测到官方目标区域内停稳 | 91 / 100 |

全部三类检查同时通过的任务：70 / 100。物理实测最大倾角 82.564°；因超过 20° 或异常位姿而中止的检查：10 项。

## 方法和判据

- 使用原始 32 个独立关节的 RSI 待机姿态、原始机器人碰撞体、质量及关节力矩限制。每项测试开始前重置机器人和三个交互物体，测试中通过轮关节驱动运动，不改变基座位姿。
- 物理步频 120 Hz，测量 10 Hz。末段平移指令上限 0.15 m/s，起点转向上限 0.3 rad/s；停车空间结论仅覆盖该速度下的局部驶入。静置要求机身倾角 <5°、保持关节误差 <0.05 rad、平面漂移 <0.05 m；末段停车要求目标误差 ≤0.1 m、线速度 <0.03 m/s、角速度 <0.05 rad/s，连续 1 秒保持。
- 真实 PhysX 接触用于检查自碰和非地面支撑接触，冲量阈值为 0.001 Ns。竖直法向绝对值 >0.7 且接触高度 <0.08 m 的点作为支撑；接触地毯边缘等斜面/侧面的事件单独保留。
- 起点测试使用初始物体布局。交互任务的终点测试使用冻结的全部物体停放布局，对照任务使用初始布局；未实测从起点完成搬运后到达终点的完整任务。
- 末段入口为经过几何筛查的 0.75 m 直线，优先采用参考路径的末端方向，必要时搜索其他入场方向。这是终点空间及轮驱停车测试，不计作导航算法成功率。无可用直线入口时保留“尚未验证曲线进入”的结果。
- 倾角保护中止不等于已完整观测到侧翻落地；伴随大幅位姿跳变或非有限状态的案例归为仿真失稳/求解异常，原始中止状态保留在 JSON。
- 近中心停车的 0.1 m 是附加诊断要求，官方到达仍按各任务的 `goal_tolerance_m`（本版 0.5 m）。报告另列目标区域内连续 1 秒停稳的观测；近中心诊断未通过不直接等同于官方到达失败。接触和姿态异常继续单独保留。
- 距离采用真实待机碰撞外形在 0.03 m 栅格上的投影估计。补充 1.5–12 cm 高度的低矮结构作为诊断。低矮地毯/地台可能位于轮子下方，投影重叠须结合实际接触和稳定性判断，不能直接当作三维碰撞距离。
- 主测试物理 GPU 为 0、2、3，补测为 0、2，未使用 5、6、7。原冻结 runtime 的全部哈希仍一致。
- 每项试验在 World.reset 后显式恢复所有交互物体的位置和朝向，并断言误差 <0.1 mm / 四元数误差 <1e-4；出现异常位姿后执行完整物理重置。初次物理初始化在远离场景的暂存位置完成，测量从任务指定起点开始。
- 较早批次因 Isaac Sim 4.2 在重置时覆盖物体默认位置而作废，其统计未纳入本报告；本报告仅使用 verified 目录下重新执行的结果。

## 未通过项目

| 任务 | 检查 | 最大倾角（°） | 非支撑接触点 | 主要原因 |
|---|---|---:|---:|---|
| S01-T02 | 起点静置/转向 | 5.625 | 150 | tilt_over_5deg, joint_hold_error, non_support_contact, initial_hold_failed |
| S01-T05 | 末段驶入/停车 | 11.981 | 1330 | tilt_over_5deg, joint_hold_error, non_support_contact, timeout |
| S01-T05 | 终点静置 | 29.357 | 11 | tilt_over_5deg, non_support_contact, unstable |
| S01-T08 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S01-T09 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S01-T09 | 终点静置 | 28.290 | 171 | tilt_over_5deg, joint_hold_error, non_support_contact, unstable, goal_hold_drift_over_5cm |
| S01-T09 | 起点静置/转向 | 2.423 | 44 | non_support_contact |
| S02-T10 | 起点静置/转向 | 1.496 | 416 | non_support_contact |
| S03-T01 | 末段驶入/停车 | 20.546 | 517 | tilt_over_5deg, joint_hold_error, non_support_contact, self_contact, unstable |
| S03-T01 | 起点静置/转向 | 82.564 | 343 | large_pose_jump_after_contact, tilt_over_5deg, joint_hold_error, non_support_contact, self_contact, unstable, initial_hold_failed |
| S03-T04 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S03-T07 | 末段驶入/停车 | 1.588 | 10 | non_support_contact |
| S03-T09 | 末段驶入/停车 | 0.087 | 1472 | non_support_contact, timeout |
| S03-T09 | 终点静置 | 1.773 | 642 | joint_hold_error, non_support_contact |
| S04-T02 | 末段驶入/停车 | 60.298 | 1203 | tilt_over_5deg, joint_hold_error, non_support_contact, self_contact, unstable |
| S04-T02 | 终点静置 | 20.796 | 8 | tilt_over_5deg, joint_hold_error, non_support_contact, unstable |
| S04-T03 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S04-T03 | 终点静置 | 2.923 | 111 | joint_hold_error, non_support_contact, goal_hold_drift_over_5cm |
| S04-T05 | 末段驶入/停车 | 1.578 | 194 | non_support_contact |
| S04-T05 | 终点静置 | 1.578 | 7 | non_support_contact |
| S04-T07 | 末段驶入/停车 | 0.203 | 28 | non_support_contact, timeout |
| S04-T08 | 起点静置/转向 | 1.386 | 406 | non_support_contact |
| S04-T09 | 起点静置/转向 | 1.496 | 1885 | joint_hold_error, non_support_contact, timeout |
| S05-T06 | 起点静置/转向 | 1.836 | 1899 | non_support_contact, timeout |
| S05-T09 | 起点静置/转向 | 2.172 | 2200 | non_support_contact, timeout, initial_hold_failed |
| S05-T10 | 起点静置/转向 | 0.000 | 4 | non_support_contact |
| S06-T05 | 起点静置/转向 | 0.001 | 104 | non_support_contact |
| S07-T01 | 末段驶入/停车 | 0.048 | 0 | timeout |
| S07-T01 | 终点静置 | 0.000 | 667 | nonfinite_physics_state, non_support_contact, self_contact, unstable |
| S07-T01 | 起点静置/转向 | 60.814 | 993 | large_pose_jump_after_contact, tilt_over_5deg, joint_hold_error, non_support_contact, self_contact, unstable, initial_hold_failed |
| S07-T05 | 末段驶入/停车 | 0.048 | 0 | timeout |
| S07-T05 | 终点静置 | 21.191 | 11 | tilt_over_5deg, joint_hold_error, non_support_contact, unstable |
| S08-T09 | 末段驶入/停车 | 0.131 | 0 | timeout |
| S09-T03 | 末段驶入/停车 | 0.118 | 511 | non_support_contact, timeout |
| S09-T03 | 终点静置 | 24.267 | 17 | tilt_over_5deg, joint_hold_error, non_support_contact, unstable |
| S09-T04 | 末段驶入/停车 | 2.287 | 1789 | non_support_contact, timeout |
| S09-T05 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S09-T06 | 起点静置/转向 | 2.240 | 4526 | joint_hold_error, non_support_contact, timeout, initial_hold_failed |
| S09-T07 | 起点静置/转向 | 0.001 | 959 | non_support_contact, initial_hold_failed |
| S09-T10 | 末段驶入/停车 | 2.259 | 272 | non_support_contact |
| S09-T10 | 起点静置/转向 | 2.298 | 22 | non_support_contact |
| S10-T06 | 末段驶入/停车 | — | 0 | no_0_75m_straight_entrance_with_0_025m_margin |
| S10-T09 | 末段驶入/停车 | 0.634 | 727 | joint_hold_error, non_support_contact, self_contact |
| S10-T09 | 起点静置/转向 | 0.007 | 3 | non_support_contact, initial_hold_failed |

具体接触对象、坐标、时序、最大漂移及原始报告路径见 `failed_checks.csv` 和 `summary.json`。原始物理证据位于 `checks/Sxx/`。

## 后续处理

应优先修正实际发生接触、倾斜或漂移的起终点，并在独立的新数据版本中复测。几何投影间距不足 5 cm 但物理通过的点单独标记为较近，不与实际碰撞混为同一结论。完整导航、物体搬运和多次随机复现实验仍属于后续验证范围。

## 官方到达范围补测

对中心停车未通过的 20 个任务，补测原定 0.5 m 到达范围内的停车。入口距目标 0.75 m，名义刹车距离为 0.45 m，仍要求连续 1 秒停稳，并通过相同的姿态和接触检查。

合并主测试和补测，**95/100** 个任务观测到在官方范围内连续 1 秒停稳；其中 **89/100** 同时通过姿态、关节保持及无异常接触检查。前一数字允许途中或停车时存在接触报警。两者都是局部终点空间检查，不是完整导航任务成功率。

尚未通过所测末段入口验证的任务：S01-T05, S01-T09, S03-T01, S04-T02, S04-T03, S04-T05, S09-T04, S09-T05, S09-T10, S10-T06, S10-T09。未验证的曲线入口仍可能可行；终点中心静置异常也不等同于整个 0.5 m 范围不可用。

`goal_reached_and_stopped` 仅表示距离与速度满足停车条件；补测通过还要求姿态、关节保持及接触检查达标。接触报警须结合具体部位解释，不能一律称为失稳或不可达。

| 任务 | 补测通过 | 最大倾角（°） | 非支撑 / 自碰接触点 | 结束原因 |
|---|---|---:|---:|---|
| S01-T05 | 否 | 8.470 | 262 / 0 | goal_reached_and_stopped |
| S01-T08 | 是 | 0.000 | 0 / 0 | goal_reached_and_stopped |
| S01-T09 | 否 | — | — | no_screened_straight_entry_into_official_goal_region |
| S03-T01 | 否 | 3.929 | 665 / 238 | goal_reached_and_stopped |
| S03-T04 | 是 | 0.001 | 0 / 0 | goal_reached_and_stopped |
| S03-T07 | 是 | 1.588 | 0 / 0 | goal_reached_and_stopped |
| S03-T09 | 是 | 0.001 | 0 / 0 | goal_reached_and_stopped |
| S04-T02 | 否 | 60.298 | 1203 / 1214 | unstable |
| S04-T03 | 否 | — | — | no_screened_straight_entry_into_official_goal_region |
| S04-T05 | 否 | 1.578 | 10 / 0 | goal_reached_and_stopped |
| S04-T07 | 是 | 1.581 | 0 / 0 | goal_reached_and_stopped |
| S07-T01 | 是 | 0.000 | 0 / 0 | goal_reached_and_stopped |
| S07-T05 | 是 | 0.000 | 0 / 0 | goal_reached_and_stopped |
| S08-T09 | 是 | 0.131 | 0 / 0 | goal_reached_and_stopped |
| S09-T03 | 是 | 0.022 | 0 / 0 | goal_reached_and_stopped |
| S09-T04 | 否 | 2.287 | 25 / 0 | goal_reached_and_stopped |
| S09-T05 | 否 | — | — | no_screened_straight_entry_into_official_goal_region |
| S09-T10 | 否 | 2.259 | 8 / 0 | goal_reached_and_stopped |
| S10-T06 | 否 | — | — | no_screened_straight_entry_into_official_goal_region |
| S10-T09 | 否 | 0.150 | 18 / 0 | goal_reached_and_stopped |

## 独立完整重置复核

以下试验重新启动仿真进程并完整重置物理世界，复核严重初始化异常是否仍然出现。

- S01-T02：初始化未通过综合判据；最大倾角 6.737°，非支撑接触点累计 4168，结束原因 `timeout`。
- S03-T01：初始化未完成（静置期间保护中止）；最大倾角 82.564°，非支撑接触点累计 343，结束原因 `unstable`。
- S04-T07：初始化通过；最大倾角 0.001°，非支撑接触点累计 0，结束原因 `turn_completed_and_stopped`。
- S05-T09：初始化未通过综合判据；最大倾角 2.172°，非支撑接触点累计 2299，结束原因 `timeout`。
- S07-T01：初始化未完成（静置期间保护中止）；最大倾角 60.814°，非支撑接触点累计 993，结束原因 `unstable`。
- S09-T06：初始化未通过综合判据；最大倾角 2.116°，非支撑接触点累计 5820，结束原因 `timeout`。
- S09-T07：初始化未通过综合判据；最大倾角 0.001°，非支撑接触点累计 994，结束原因 `turn_completed_and_stopped`。
- S10-T09：初始化未通过综合判据；最大倾角 0.007°，非支撑接触点累计 3，结束原因 `turn_completed_and_stopped`。

补测证据位于 `goal-region/Sxx/`，独立复核证据位于 `confirmations/Sxx/`。重复接触点数量是累计事件数量，不是独立障碍物个数。

## 起点净空与异常分级

单独看静置阶段的倾角、关节保持、漂移与最终速度，96/100 个起点达标；加入无异常接触的综合判据后为 93/100。仅因接触判据未通过的起点：S05-T09, S09-T07, S10-T09。这类点不能直接称为失稳，转向阶段结果仍需另外查看。

按原障碍高度带与真实待机碰撞外形的保守栅格投影，40/100 个起点的初始间距估计小于 5 cm。此值是约 3 cm 分辨率下的投影余量，不是精确三维表面距离；不能据此直接判定实际碰撞。

对应任务：S01-T10, S02-T03, S02-T04, S02-T05, S02-T06, S02-T07, S02-T09, S02-T10, S03-T07, S03-T09, S03-T10, S04-T02, S04-T03, S04-T05, S04-T09, S04-T10, S05-T01, S05-T02, S05-T03, S05-T04, S05-T07, S05-T08, S06-T05, S06-T06, S07-T03, S07-T05, S07-T06, S07-T08, S07-T10, S08-T01, S08-T03, S08-T04, S08-T05, S08-T06, S08-T10, S09-T03, S09-T05, S09-T09, S10-T06, S10-T09。

下表仅列静置初始化综合判据未通过的点。单次轻微接触、明显倾斜和求解发散须分别理解；详细事件与复核结果保留在原始数据中。

| 任务 | 静置阶段最大倾角（°） | 静置漂移（m） | 静置非支撑接触点 |
|---|---:|---:|---:|
| S01-T02 | 5.625 | 0.05959 | 149 |
| S03-T01 | 82.564 | 99.52465 | 343 |
| S05-T09 | 2.172 | 0.00476 | 1 |
| S07-T01 | 60.814 | 65962.29111 | 993 |
| S09-T06 | 2.159 | 0.09470 | 770 |
| S09-T07 | 0.000 | 0.00110 | 958 |
| S10-T09 | 0.006 | 0.00536 | 3 |

超过 20°或出现异常位姿时提前保护中止。伴随大幅位姿跳变的结果归为仿真失稳，不能视作真实机器人侧翻角度预测。

## 实测图表

![100 个任务的起终点检查](endpoint-results.png)

图中 CHECK 表示该项未通过或尚未证明安全到达，不能一律解释为整个任务失败。

![初始化异常及独立复核](initialization-anomalies.png)

![异常起点的局部净空与早期接触](start-clearance-detail.png)

此图仅显示静态结构及机器人起始投影；红点来自初始化前 1 秒的实际接触记录。低矮投影重叠须结合物理证据判断。
