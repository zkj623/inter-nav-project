# 数据字典与核验规则

[项目入口](README.md) · [实验结果](RESULTS.md) · [复现步骤](REPRODUCE.md)

从 [records/runs.csv](records/runs.csv) 找一次启动，从 [records/stages.csv](records/stages.csv) 看它走过哪些步骤，最后用 [records/audit.csv](records/audit.csv) 核对结论。以 S03 在线回合为例，检索 `system03` 即可关联各表。

## 计数与关联键

| 文件 | 行数 | 主键与用途 |
| --- | ---: | --- |
| [runs.csv](records/runs.csv) | 331 | `name`。包括正常、失败、历史诊断、启动异常和关闭异常。`runner_exit` 是进程结果。 |
| [not_run.csv](records/not_run.csv) | 29 | `name`。已登记、未启动，与启动表互斥。 |
| [versions.csv](records/versions.csv) | 124 | `version` 对应运行时的版本。`base` 为已记录的父版本，`program_sha` 为入口指纹，`seal` 为源码清单的指纹。 |
| [audit.csv](records/audit.csv) | 175 | `run` 对应 `runs.name`。含复核后的任务、附加接触、绕行和受控停止。 |
| [motion.csv](records/motion.csv) | 175 | `run` 与复核表一一对应。含真实运动、停车、相机调用、受力及几何检查。 |
| [stages.csv](records/stages.csv) | 55 | 按 `run` 查代表性试验的时刻、试探、位移、释放和退出结果。 |

CSV 使用 UTF-8，布尔列为 `True` 或 `False`，空单元格表示未记录或不适用。距离、角度、时间和力由字段后缀表示，例如 `_m`、`_mm`、`_deg`、`_s` 和 `_N`。`goal_mm` 是底盘到导航目标的距离，`moved_cm` 是篮子的水平位移。两者不能混用。

## 怎样判定通过

1. 查看 `calibrated_pass` 或总账中的 `qualified_pass`。它结合初态、时间与标定、任务执行、禁碰告警和停车检查。停车位置容差为 55 mm，最后一秒的最大线速度须小于 0.012 m/s。仅有 `reached`、`completed` 或退出码 0 都不够。
2. 对实际抓住篮子完成清障的回合，另看 `calibrated_contact` 或 `qualified_extra`。复核包含指端与网格、2.5 mm 的几何穿入上限，以及搬运时的夹持与保持或推移时的接地和释放顺序。纯绕行的附加接触项不适用。
3. `refusal` 为受控停止。无路且无法确认可靠转移时，撤手停止可被记为正确反应。导航未完成，单独统计。
4. 公开的 `verify` 复核保存的判据、表间一致性、配对和哈希。完整逐点接触计算需要数据盘中的原始轨迹、网格和历史审计工具。

## 决策序列

| 子集 | 物理回合 | 步骤 | 来源 |
| --- | ---: | ---: | --- |
| [observed](records/decisions/observed/) | 32 | 84 | 实际观测，包括三相机、纯测距、直接动作和绕行。`live_calls` 表示当前回合调用 ACT 的次数。 |
| [replayed](records/decisions/replayed/) | 32 | 100 | 8 份固定接近记录与 4 个控制组合。`source_prefix` 指向接触前的来源，当前回合无新 ACT 查询。 |

每个子集包含以下文件。

- `observations.jsonl` 是逐步观测。`row` 为匿名关联键，`step` 是阶段，`observed` 包含当时已经能观测的量。`early` 和 `near` 描述接近和近场定位，`observed_route` 是通路判断，`slide_test`、`lift_test` 和 `repeated_slide` 仅在相应试探后出现。
- `choices.csv` 以 `row` 关联观测。`selected` 是当时实际选择，`sequence` 从 0 开始，`next_row` 指向下一步。`forced=True` 表示预设动作，共 10 条，均在 observed 子集中。
- `episodes.csv` 以 `episode` 关联选择，以 `record` 关联启动表。存放任务身份、策略版本、最终结果、执行历史和 `physical_run_sha`。这些字段供审计与分组，不能作为当时可用的感知输入。
- `room_folds.csv` 记录四种留一房间划分。每个 `held_room` 下同一房间的全部回合进入同一侧，按 `episode` 读取 `role`。同一运行和同源接近记录的多个时间步互相关联，不能随机拆成训练和测试行。
- [matched_lifts.csv](records/decisions/observed/matched_lifts.csv) 关联 10 组主动与直接搬运保持参照。`probe_present` 用来筛出真正有试提量的 6 组。

`selected` 是已有控制器的行为记录。缺少同一状态下所有备选动作的物理结局，无法直接当作最优动作标签。这些房间在开发期间已使用过，留一房间表只提供拆分方式。

## 配对与测量

| 文件或目录 | 怎样读 |
| --- | --- |
| [cross/attempts.csv](records/cross/attempts.csv) · [matched.csv](records/cross/matched.csv) | `tag` 对应运行名。`arm` 的 old/new 代表控制版本，d/w 代表末端深度或腕部修正。`source`、`room`、`offset_mm` 要相同。每种比较核对 8 对，共 32 对，复用同一批 32 次执行。 |
| [cross/fidelity.csv](records/cross/fidelity.csv) · [lag.csv](records/cross/lag.csv) · [strips.csv](records/cross/strips.csv) | 接近记录对齐、底盘与篮沿的进度差、逐条去掉测距带后的敏感性。 |
| [comparisons](records/comparisons/) | `timing` 为几何控制用时，`replay_timing` 为回放用时。`load`、`fixtures` 和 `lift_labels` 核对加重、约束及试提。`online_wrist`、`alignment` 和 `finger_contact` 用于视觉与指端。`nominal_offsets`、`recovery`、`routes` 和 `solver` 保留复测、退出异常、路线及求解设置。 |
| [probes.jsonl](records/probes.jsonl) | 四个原始摆位和四个 S04 条件的精简测量。含通路判断、试探方向、试推前后条带、手部高度、测距覆盖、接触和冻结模型得分，按实际发生的阶段记录。 |
| [wrist.json](records/wrist.json) · [pad_window.json](records/pad_window.json) | 5 份末端定位输入各核对 3 种方法。另有一段四指垫冲量序列，用于检验首次制动触发时刻。内含期望值，仅供回归测试。 |

## 文件完整性与权限

- [SHA256SUMS](records/SHA256SUMS) 覆盖本目录中除清单自身以外的全部 37 个数据文件。保留 LF 换行，避免表格工具重写 CSV。
- [inputs.json](records/inputs.json) 记录 46 项场景、运动和共享输入的相对路径、字节数和 SHA-256。每个任务核对 13 项，其中部分跨任务共享。
- [requirements.json](records/requirements.json) 按工作区环境变量分组，记录 50 项外部代码、部署文件和模型指纹。使用这些文件需要相应权限。
- 总账中的 `metadata_sha`、`exit_sha`、`result_sha` 对应数据盘的提交记录、退出记录及物理结果。启动失败时结果可以缺失。`verify --workspace` 还会比对 124 个历史清单和其中 6,120 个源码文件条目，含不同版本重复引用的文件。
- 版本目录、深度、原始相机图像、模型、场景、轨迹和执行日志保留在实验室数据盘。Git 内的指纹可以验证已有文件，不能从指纹恢复文件。
