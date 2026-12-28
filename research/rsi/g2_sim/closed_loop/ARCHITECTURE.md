# 从观测到继续导航

[项目入口](README.md) · [实验结果](RESULTS.md) · [复现指南](REPRODUCE.md)

主线从 [simulation/workflow.py](simulation/workflow.py) 的 `execute` 开始。阅读上层决策时，可以先读 [policy/decision.py](policy/decision.py) 和[试探顺序](policy/probe_order.py)。两者不依赖 Isaac Sim。

```mermaid
flowchart TD
    A["到达观察点，重新估计篮子位置和朝向"] --> B{"有收臂可走的通路？"}
    B -->|有| C["绕行"]
    B -->|没有| D["ACT 接近，双腕校正，逆运动学夹持"]
    D --> E["按把手方向和距离选择第一次试探"]
    E --> F{"篮子跟随且接触可靠？"}
    F -->|贴地跟随| G["沿地面移开"]
    F -->|抬升通过| H["搬运至选定位置"]
    F -->|未确认| I{"接触仍可靠且有可用的另一种试探？"}
    I -->|有| J["执行另一种试探，必要时确认一次"]
    J -->|通过| K["按实际响应移动"]
    I -->|无| L["撤手并停止"]
    J -->|失败| L
    K --> M["释放，重新观测，规划收臂和退出路线"]
    G --> M
    H --> M
    M --> N["驶向原目标并停车"]
    C --> N
```

图中省略了定位失败、接触异常和规划失败的提前停止分支。每个阶段使用当前的轮式底盘和双臂状态。物体由仿真接触带动，运动中不重置世界。

## 1. 如何找到障碍和通路

[上层规划](../task_planning/README.md)提供已知地图、观测先验、候选站位和放置点。当前程序从工作区读取预先准备好的方案。早期巡检和多视角候选生成不计入整机回合用时。

- [near_view.py](sensing/near_view.py) 在接近途中用深度确认篮子。[pair_gate.py](sensing/pair_gate.py) 在近场组合双视角估计。程序检查篮把跨度、中心和绕竖直轴的朝向，并处理 180° 对称性。
- [nav_world.py](planning/nav_world.py) 按当前估计检查收臂通路。定位未通过时不能凭空认定路已清空。
- [stage_adapter.py](planning/stage_adapter.py) 使用 3 cm 网格和高度分层轮廓重新求解退出路径。[wheel_tracks.py](planning/wheel_tracks.py) 处理轮迹与地面接缝。[swept_guard.py](planning/swept_guard.py) 是额外的扫掠诊断，没有默认加入 v110 主流程。

## 2. ACT 怎样交给近场控制

[terminal_eyes.py](sensing/terminal_eyes.py) 在同一物理时刻获取头部与双腕图像，检查尺寸、黑屏、时间戳和渲染过程中的关节变化。[actor.py](sensing/actor.py) 加载由实验室提供的冻结 ACT 模型及其视觉处理模块。部署代码的出处可参见[已有视觉研究](../interaction_study/vision/README.md)和[腕部控制](../interaction_study/wrist/README.md)。

一次请求输入三张 224 × 224 RGB 图像和 16 维关节状态，返回 50 × 16 的动作块。控制器对前 10 步做位置和速度限幅，以 20 Hz 执行后再查询。仿真器提供的额外分割和深度证据在预测后留存，供审计使用。

[grasp.py](simulation/grasp.py) 的 `live_reach` 在夹紧前交接给局部控制器。[terminal.py](control/terminal.py) 用近场深度确定中心，再由 [alignment.py](policy/alignment.py) 选择横向修正。

| `--lateral` | 改变的部分 |
| --- | --- |
| `wrist` | 默认。至少 3 次有效测量，在最近至多 5 次中求中位数。横向绝对中位差低于 1.7 mm、与深度差小于 7 mm 时采用差值的 74%，限幅 ±4 mm。否则沿用深度锚点。 |
| `depth` | 不加末端横向修正，ACT 接近时仍有腕部图像。 |
| `constant` | 在深度锚点上叠加 −1.7 mm 的固定标定。 |
| `agreement` | [一致性融合](policy/fuse_reliable.py)按双腕差异、离散程度与深度误差加权。证据不足时回退到固定标定。 |

这里的修正发生在 ACT 与逆运动学控制交接处。固定底盘研究中的连续伺服有单独的[实验协议](../interaction_study/wrist/README.md)。

## 3. 怎样选择推还是搬

[choose](policy/probe_order.py) 根据把手轴与预期位移夹角、4° 余量、标称摩擦系数 0.9 和两种路径的耗时估计安排先后。它不读取试件的固定、限高或加重标签。实际执行由 [decide](policy/decision.py) 通过回调请求测量。接近路径可走时提前绕行。

| 试探 | 观察什么 | 对后续动作的约束 |
| --- | --- | --- |
| [短程试推](sensing/slope_scan.py) | 约 12 mm 试探前后的篮沿条带、位移方向、接触比例 | [跟随量复核](policy/follow_plane.py)比较篮沿和底盘沿目标方向的进度。落后超过 1.5 mm 会否决已通过的试推。复核无法把失败变成通过。 |
| [竖向试提](policy/probe_live.py) | 两手实测高度、相对篮沿距离、跟踪误差与受力，50 帧含 10 帧参考 | [试提判据](policy/lift.py)要求两侧篮沿抬升各至少 5 mm、相差至多 6 mm、手部抬升各超过 6 mm、模型得分至少 0.5，并通过接触和可退出检查。 |
| [限制后的再次确认](policy/decision.py) | 已先试提且受限，第一次试推达到目标但跟随不足 | 仅在原始试推合格、落后在 (1.5, 4] mm、篮沿前进至少 8 mm、接触比例至少 80% 时允许再确认一次。 |

先试推失败后，只有已完成短行程且双侧接触比例至少 80% 才转去试提。先试提时，[早期滑移检查](control/follow_test.py)监测手和篮沿是否同步。两类试探均未确认时返回 `defer`。冻结树模型给出的分数用于判别，未经成功概率校准。当前流程由规则、已训练模型和反馈保护组成，没有在这组整机记录上训练强化学习策略。

## 4. 移动、放手和验证

[Robot.tick](simulation/robot.py) 在 120 Hz 的物理时钟上发送车轮、双臂和夹爪命令，汇总接触与姿态。持续推移时，[压力保护](control/pressure_stop.py)将四块指垫的冲量换算成力，在最近 12 个物理步中检查是否同时有均值低于 2 N 和高于 16 N 的指垫。满足条件会触发制动逻辑。它不保证所有情况下都能及时停住。

搬运时控制器检查夹持、保持与放下时的支承。释放后重新观察篮子和地图，规划退路、收臂位置和驶离路径。`finish_drive` 检查终点位置与停车速度。最终通过还要结合独立复核中的初态、时钟、禁碰与接触证据，详见[数据字典](RECORDS.md)。

## 5. 哪些信息由模拟器提供

[environment_case.py](simulation/environment_case.py) 在仿真初始化前布置对照。[scene.py](simulation/scene.py) 设置物理世界、驱动、照明和接触回调。底盘定位、关节状态、局部距离条带和受力来自仿真。物体真值用于试件布置、异常保护和评分。简化的深度射线没有覆盖真实相机噪声和死区。

离线回放由 [evaluation/replay.py](evaluation/replay.py) 提供。它与仿真共用动作选择和跟随量判据，读取已有观测与试提得分。原始深度配准、树模型重算以及可选的逐帧 ACT 推理见 [evaluation/lab.py](evaluation/lab.py)。
