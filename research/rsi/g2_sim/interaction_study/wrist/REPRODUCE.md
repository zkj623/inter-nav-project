# 双腕复现

以下命令从仓库的 `research/rsi/g2_sim/interaction_study/wrist` 开始。公开检查只需要 Python 3.10 以上标准库，保留断言。脚本按冻结文件的原始字节校验，协议中的 CSV 保留 CRLF。

## 复算表格与核对代码

```bash
python3 -B -S verify.py
python3 -B -S stage.py --external
```

[verify.py](verify.py)复核主试验、间距消融及复测的配置、计划、计分和配对，区分计划数与已评分数。它还校对前期 16 条引用、标定诊断和间距中位数。加 `--csv` 仅打印重算的 [methods.csv](records/methods.csv)。[stage.py](stage.py)复用同级 [vision](../vision/README.md) 中相同字节的模型接口、几何代码和服务模板，分别替换为 [policy_wrist](scripts/policy_wrist.py) 和 [policy_span](scripts/policy_span.py) 入口，校验协议绑定的源码并列出需要自备的文件及 SHA-256。默认不写盘。

## 在授权数据盘复核原始结果

`W` 指向已结束的 `wrist-20261225` 工作区。以下命令只读本人拥有的普通文件，不接受软链接。不要把输出重定向回原始工作区。评分器须与 [固定版本](../vision/scripts/score_pinned.py) 的摘要一致。它只读取仿真采样，不运行 ACT。附加诊断和 CPU 回放仅读已有记录，若随后补齐，相关空列可能变化。

```bash
python3 -B -S collect.py "$W" | diff -u records/trials.csv -
python3 -B -S collect.py "$W" --exclusions | diff -u records/exclusions.csv -
```

[collect.py](collect.py) 逐行检查 `runs/<job>/audit.json`、`summary.json`、初始计划、物理结果和推理日志，以及已有的 `records/<job>.json` 与 `eval/cpu/<job>.json`。未决尝试默认报错。原全量汇总脚本预设 64 行齐全。这里按实际评分条目导出，兼容 CPU 记录的 `score_sha` 与 `source`。没有对服务器做格式迁移。

## 已录图像上的 CPU 推理

需要原授权环境的 PyTorch、NumPy、OpenCV、可信 TorchScript、几何标定和本机兼容的光栅化库。部署包内容可按 [deploy_manifest.json](protocol/deploy_manifest.json) 逐件核对。以下示例只读原已录片段，不向机器人发命令，也不产生闭环成功率。

```bash
python3 -B "$W/deploy/cpu_app.py" --mode servo --verify \
  --clip "$W/eval/sensors/servo_r_s04t07_1.npz"
```

可选模式为 `prior`、`base`、`once`、`servo`、`bound`、`guard`。每段重置状态。片段的两个数组为 `rgb[N,3,224,224,3]` 和 `qpos[N,16]`，顺序为头、左腕、右腕。输出为每次查询 50 步目标。控制器本体见 [cpu_app.py](scripts/cpu_app.py)。[replay_wrist.py](scripts/replay_wrist.py) 另需 HDF5、运动学库和 URDF，会写入新的回放结果，仅供独立工作区使用。

## 还原私有运行目录

公开仓库不分发环境、权重、CAD、URDF、场景、传感器片段、二进制库或原始轨迹。准备独立的 Linux 数据盘工作区，沿用 [alignment](../alignment/README.md) 的授权上游和 [vision](../vision/REPRODUCE.md) 的准备结果。将 `alignment/scripts/setup.sh` 放在该工作区的 `env/setup.sh`，以 `alignment/scripts/runtime.sh` 设置 `LAB`、`PY`、`TR`、`X`、`O`、`CODE` 等变量。需要同一版 `scripts/transfer_live.py`、四个预处理房间及 `results` 下与布局哈希匹配的初始请求。近似路径或新资产会被拒绝。

不带 `--with-site` 仅重建公开源码和配置。恢复原受限包装器时，使用数据盘工作区父目录 `G2_DATA_PARENT`、原登录主目录 `G2_LOGIN_HOME` 和原三相机实验目录 `TR` 的准确绝对路径字符串。以下命令生成新目录，拒绝覆盖现有目录，包装器仍须通过原 SHA 校验。

```bash
export G2_DATA_PARENT="$(dirname "$LAB")" G2_LOGIN_HOME="$HOME"
export V="$LAB/wrist-20261225" OLDV="$LAB/vision-20261224"
python3 -B -S stage.py --with-site --external --out "$V"
export WI="$V/scripts" VI="$V/scripts"
```

按列出的原相对路径提供有权限的依赖，并核对清单。需要与原 Isaac Sim 环境相同的缓存、锁目录、可用 GPU 和磁盘空间。geometry 与相机准备代码见 [rig_build.py](scripts/rig_build.py)、[finger_mask.py](scripts/finger_mask.py)、[source_geometry.py](scripts/source_geometry.py) 和 [eye_calibrate.py](scripts/eye_calibrate.py)。[pinch_scan.py](scripts/pinch_scan.py) 使用 python-fcl 做静态网格近接检查。已冻结的协议优先用原始标定和间距配置，重新生成的文件可能改变哈希。

以下仅记录原有仿真入口，**本次收尾没有运行这些命令**。只在新的完整授权工作区、显式分配空闲设备后运行。先切到 `LAB`。例子只列出 S04-T07 的反向摆位，`SLOTS` 为已分配的设备编号列表。

```bash
cd "$LAB"
"$PY" -B "$WI/wrist_queue.py" prior,once,base,servo --lane b --slots "$SLOTS" --rooms S04-T07 --directions r
"$PY" -B "$WI/wrist_queue.py" guard,bound --lane b --slots "$SLOTS" --rooms S04-T07 --directions r
```

完整设计见 [首轮](protocol/cases.csv)、[间距](protocol/span_cases.csv) 和[反序复测](protocol/repeat_cases.csv)。a 对应 S01、S03，b 对应 S04、S05。同一队列相邻摆位反转方法顺序。复测入口 [repeat_lane.py](scripts/repeat_lane.py) 另按复测表读取交换后的分组。控制器、评分和现场依赖须逐个通过哈希检查。在隔离目录完成后，可分别用 [grade_wrist.py](scripts/grade_wrist.py)、[outer_contact.py](scripts/outer_contact.py) 和 [relocalize.py](scripts/relocalize.py) 生成传感器、接触和离线定位证据。勿在原结果目录混写。

## 原任务的首轮表与诊断

[primary_tables.py](scripts/primary_tables.py) 只汇总首轮 32 条，需要各条原始物理采样、记录、CPU 回放和外指复核文件。把脚本放在前述新工作区并设置好环境后，用 `"$PY" -B "$WI/primary_tables.py" main32` 写入全新的 `eval/main32`。需要首个三秒窗口的指力分配时，使用 [load_balance.py](scripts/load_balance.py) 和相同的目录名。此次归档仅交叉核对已落盘主表，未补做物理或传感器实验。

[开爪轮廓监测](scripts/check_camera.py)为独立的离线诊断。原目录的 `deploy` 内另有 `self_check.py`、`check_camera.py`、`assets/hand_template.npy` 和 `assets/template_calibration.json`。前两项见本目录的 `scripts`，后两项来自 [self_test.py](scripts/self_test.py) 和 [package_monitor.py](scripts/package_monitor.py) 的源域模板与配置。二进制模板不在仓库中。
