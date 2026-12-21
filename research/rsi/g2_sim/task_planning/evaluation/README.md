# 评估口径与数据来源

[结果页](../RESULTS.md)列出 2026-12-21 的编织篮开发记录。运行 `python -B -S verify.py` 时以 `task_planning/` 为当前目录。校验器读取提交中的 CSV 和源码摘要，全程不会调用仿真器。`--archive "$ROOT"` 另外读取授权数据盘上的原始汇总、观测索引、计划和评分文件。`--replay DIR` 比对新生成的单任务、整间房或全量 CPU 结果。

## 每张表的分母

| 表 | 记录单位与来源 |
| --- | --- |
| [coverage.csv](../records/coverage.csv) | 10 间房的采集和纳入状态，取自 `handoff-20261221/coverage.csv` |
| [prefixes.csv](../records/prefixes.csv) | 7 间房 × 2 个观测策略 × 4 个前缀，`selected` 指首次完整交接 |
| [instances.csv](../records/instances.csv) | 两种策略入选前缀中的 15 + 21 条局部实例记录，部分是同一物体的不同观测 |
| [plans.csv](../records/plans.csv) | 70 项任务 × 2 个观测策略 × 2 个搜索模式。来自 `results/bkevala01` 的 S01–04 与 `bkevala04` 的 S05–07 |
| [postures.csv](../records/postures.csv) | `results/bkbaysS01d` 至 `bkbaysS07d` 共 70 行。`try_one=1` 的 42 行纳入单物体站位对照 |
| [cpu.csv](../records/cpu.csv) | `results/bcpt07/all/tasks.csv` 中 70 项 d 策略决策，和四组路线中的 d/robust 组交叉核对 |
| [local_pose.csv](../records/local_pose.csv) | 同一组抓前、放置后的深度，各用两种裁剪方法拟合，来自 `bklcheck02` |
| [pose_cases.csv](../records/pose_cases.csv) | `bklcheck01`、`bklcheck02` 对相同 18 个构造输入的判定，`desired=0` 表示应该拒绝 |
| [torque.csv](../records/torque.csv) | `bktorque01/limits.csv` 里的高度容差与载荷组合，单位为 mm、kg、N·m |
| [phase2.csv](../records/phase2.csv) | 本机运行原版脚本的两条停车记录，取自 `handoff-20261221/phase2.csv` |
| [basket_physics.csv](../records/basket_physics.csv) | 五次自定义尝试，取自 `handoff-20261221/basket-physics.csv`。未走完全程时记录中止位置 |
| [physical_checks.csv](../records/physical_checks.csv) | 五次运行各 38 个检查项，共 190 行，来自 `results/bkgrade_<tag>/summary.json` |

`records_io.collect` 只投影上述表格的指定字段。`verify.py` 对比重建的字节、任务标识、集合、统计和执行授权标记。`evaluation/evidence.py` 检查两个评估批次中 280 份输入决策及其观测来源哈希。[决策摘要](decision_hashes.json)从原始 70 项任务 JSON 计算，对象键排序并忽略 `inputs.bundle`。其余字段包括坐标、路径和姿态候选都参与摘要。校验表格和来源不会重跑感知模型或重新执行物理动作。

### 几何字段

- `reference_n` 是乐观移除模型的参考件数。0 对应纯导航，正数对应交互任务。`optimistic_exact` 比较在乐观模型中得到的第一组最少移动物体与参考集合。
- `issued` 表示有候选。`local` 是候选移动顺序，采用 B01 等局部标识。`same_set` 比较实际提出的移动集合与参考标签。标签只用于事后评分。
- `actual_ok` 用场景实际初始几何检查计划。`band_ok` 进一步检查放置误差并集。`band_flags` 中 `placement`、`depart`、`reopened` 分别对应落点可放置、从实际放手处退出、原始起终点重新连通。没有路线时两个通过字段均为 0。
- `candidate` 只表示独立姿态筛查找到候选。`physical_execution_authorized` 必须始终为 0。不具备可执行轨迹的方案不会因为路线或姿态分数而获得执行权限。

## 评分源码

[snapshot](snapshot/) 保存原始版本，以 [sources.json](sources.json) 逐文件核对。`bk_paths.py` 是当时的出方案入口。`bk_evaluate.py` 在读入标签前检查封存输入，`bk_review.py`、`v1_relay_check.py` 和 `v1_gridcheck.py` 独立复查扫掠、占用与连通性。`bk_bays.py` 和 `bk_geometry.py` 对照展开位置，`bk_lcheck2.py` 检查局部深度拟合。它们是审计用的原始代码，需要归档中的配套模块。开发和复算入口见 [CPU 规划器](../cpu/README.md)与[复现步骤](../REPRODUCE.md)。

## 早期实验与版本边界

同一个 Sxx-Txx 在不同基准版本中可能有不同的物体、起点和地图。下列旧版材料在原数据盘保留，不并入编织篮主表。

- 混合物体 v1 使用 [7abda1c3](https://github.com/zkj623/inter-nav-project/commit/7abda1c306bbbbdf134e572949c19af91e0c16ef) 与[原导航入口](https://github.com/zkj623/inter-nav-project/commit/3f68ee7f066e681ebec0b1878842189b26abf48e)。`results/verifyrelay04/groups.csv` 中允许替代落点的交互几何复核为 63/80，限定基准落点为 2/80。`results/v1pairs01/summary.csv` 中导航基线到达 10/20，严格通过 7/20。调整控制后到达 9/20，严格通过 8/20，路径效率下降。已冻结的混合物体程序和输入位于 `artifacts/G2-V1-planner-1.1.zip`。
- v0 的主动选帧和旧版场景复核保留在 `artifacts/G2-active-planner-1.4.zip` 和 `artifacts/report.md`。初期 S02 一部分接触压缩流曾在复跑时被覆盖，首轮审计与随后完整复跑分开保存。没有使用这部分材料支撑本页编织篮统计。
