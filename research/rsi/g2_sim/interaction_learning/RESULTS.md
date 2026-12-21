# Genie02 交互学习实验记录

截至 2026-12-21 的服务器快照。[返回运行说明](README.md)

## 1. ACT 编织篮与双篮

[逐次记录](records/basket_trials.csv) 包含 20 组、750 次固定底盘仿真，包括同一摆位在不同模型下的重复测试。按 `group` 及 `asset` 查看 [汇总](records/basket_summary.json)。下面按完整成功 `complete_success` 计数。

| 训练标识 | 训练 / 离线验证轨迹 | 训练步数 | 编织篮 | 矩形篮 |
|---|---:|---:|---:|---:|
| wb19c | 64 / 3 | 65,000 | 26/36 | 未测 |
| wb19c 同权重复测 | 同上 | 同上 | 26/36 | 未测 |
| joint 双篮 | 182 / 25 | 130,000 | 6/36 | 17/22 |
| j180 双篮 | 182 / 25 | 180,000 | 21/36 | 20/22 |
| wb21k | 90 / 3 | 65,000 | 16/36 | 未测 |

- C 即 `wb19c`。36 个仿真摆位 ID 与其 67 条清单 ID 无交集。两次的模型和摆位计划摘要逐例一致，25 个摆位两次都成功。复测时 `xy17_far_009` 转为成功，`basket_woven_genwide_p2228` 转为失败。不能把两次当成 72 个独立摆位。
- 原评估脚本 `$X/wb19eval.py` 按采样周期累计约 3 秒，要求抬升至少 0.15 m、倾角至多 20°、物体相对 TCP 漂移至多 0.02 m。还会检查非手部碰撞、落地和保持后丢失。`complete_success` 还要求执行未提前终止。另列的 `strict_3s_hold` 增加了手指力阈值。不同字段分开使用。
- C 与 j180 使用 [train42.py](act/woven/train42.py)，三视角、ResNet18、按物体归一化、阶段采样、绝对关节目标、batch 4、初始学习率 1e-4、余弦衰减。[原始摆位方案](records/wb19plan.json) 和 [微调方案](records/wb_n21ftplan.json) 保留数据顺序与采样依据。
- 12 月 21 日的 `wb21ftl0`、`wb21ftl`、`wb21ftm` 均从 C 微调 5,000 步，依次采用原 64 条、扩充 90 条、扩充后按新旧轨迹加权。三个末步权重已存在。整理时配套评估仍在进行，不将部分结果计入上表。

## 2. 早期 ACT 与 π0.5

[策略评估记录](records/policies.json) 汇集 41 份已有 summary，排除专家动作回放。保留原始失败和评估缺失标志。按组查看协议、拆分和种子，勿合并为单一成功率。

| 训练标识 | 数据及步数 | 已记录的物理评估 |
|---|---|---|
| act_pilot4 | 4 类 8 条训练，15k | 3k 为 0/4，15k 每次执行 50 步为 0/2 |
| act_progress_v1 | 4 条训练，8k | 训练摆位 1/4 |
| act_force_v1 | 4 条训练，接续 progress 8k，再训练 8k | 训练摆位 2/4，成功物体为带盖桶和矩形篮 |
| π0.5 Focus | 129k 历史对照 | 训练摆位 lock10 为 2/4，terminal 和 continue10 各 0/4 |
| regular240_relative_v1 | 12 类，每类 18 训 2 验，合计 216 / 24 | full 每类取 1 个验证摆位，末轮 1/12 |
| pilot3_expanded_correction_v1 | 44 / 3，32k | lock10 末轮验证 0/3 |
| pilot3_phasebalanced_v1 | 44 / 3，12k | lock10 末轮验证 0/3 |
| pilot3_relabel_phase_v1 | 47 / 3，8k | lock10 末轮验证 0/3，三次均为 JOINT_TRACKING_ERROR |

π0.5 使用官方预训练基座，冻结视觉骨干，语言模型和动作专家分别使用 Gemma 2B 和 300M LoRA。16 维状态和动作补齐到 32 维，按分位数归一化。Pilot3 依次接续 Regular240、扩充纠正样本、阶段采样和重标注数据，物体为矩形篮、编织篮和脚踏桶。

Regular240 在 29,831、89,492、149,154、298,307 步均为 0/12，447,460 步通过手提箱 1/12，596,613 步通过编织篮 1/12。末轮编织篮保持期间最低抬升约 0.226 m，最大倾角约 15.5°。换种子后在三个验证摆位上为 1/3，通过手提箱，编织篮报 `CONTACT_POINT_OFF_VISIBLE_SURFACE`。种子分别为 20261127 和 20261220，同一权重在这两组评估中的摘要相同。

另有 [x_pi05 独立实验](archive/x_pi05) 和 [8 份摘要](records/x_pi05.json)。此处篮子为矩形篮。按 verified_successes，6 条示范版本在 14999 为 1/2，12 条版本为 0/2。四物体 stage2 与 stage2c 的 37999 均为 0/4，达到 10 cm 的次数不能代替完整成功。

## 3. 权重与数据位置

```bash
B=/data20t/embodied/zkj
O=$B/inter-nav-results/g2-policy-overnight-20261124
X=$B/inter-nav-results/g2-act-threecam-20261124/woven_xy90_20261217_v1/xyact_20261217_2230
TMP_PI=/tmp/zkj_g2_20261125_checkpoints/g2_pi05_lora
```

| 用途 | 路径 |
|---|---|
| ACT 编织篮 C | `$X/runs/wb19c/step_065000.pt` |
| ACT 双篮 | `$X/runs/j180/step_180000.pt` |
| ACT C 微调 | `$X/runs/<wb21ftl0 或 wb21ftl 或 wb21ftm>/step_005000.pt` |
| 早期 ACT | `$O/runs/act_pilot4/step_015000.pt` 和 `$O/runs/act_force_v1/step_008000.pt` |
| π0.5 基座 | `$O/weights/pi05_base/params` |
| Regular240 末轮推理 | `$O/checkpoints/596612/params` 与 [scope](records/configs/pi05_regular240_relative_v1_scope.json) |
| Regular240 分阶段参数 | `$O/checkpoint_backups/pi05_focus/regular240_relative_v1_<训练步数>/params` |
| 三段 Pilot3 | `$TMP_PI/pilot3_expanded_correction_v1/31999/params`、`$TMP_PI/pilot3_phasebalanced_v1/11999/params`、`$TMP_PI/pilot3_relabel_phase_v1/7999/params` |

末轮 596,613 步的零基目录名为 596612。历史评估引用的 Regular240 临时路径已经失效，使用上表中的持久路径。参数备份可用于推理和新一轮初始化。完整恢复优化器需要完整训练状态。Pilot3 临时目录可能被清理，使用前先检查。每条 HDF5 的实际位置由 [manifest](records/datasets) 中的 `cache` 给出。

[export_results.py](export_results.py) 用于在原服务器重新导出历史摘要，会更新本目录下的四份评估记录。新增实验按独立协议另行归档，保留原始日志与随机种子。
