# 编织篮感知与局部复测

这个子包把已标定的观测整理成上层规划器的 `basket-local/1` 输入。坐标系为世界系、Z 轴向上，位置用米，偏航角用度。适用范围是每个固定场景恰有三只同款直立篮子。程序不使用场景角色编号、停放标记和任务类别选择目标，也不会向机器人下发动作。

## 从归档复用观测

在 `research/rsi/g2_sim/task_planning/` 目录执行。先设置 `ROOT` 指向包含 `results/`、`src/` 与 `env/setup.sh` 的服务器归档根目录，`OUTDIR` 指向数据盘已有的输出目录。不得复用输出名称。归档环境的 `PYTHONPATH` 还包含同名的旧脚本，下面用数据盘隔离脚本启动解释器、清空旧的模块搜索路径，避免加载旧实现。输出目录需要位于工作区内。后续命令在定义这个函数的同一个 Bash 会话中执行。

```bash
run_perception() {
  bash "$ROOT/scripts/disk.sh" bash -euo pipefail -c '
    cd "$1"
    shift
    unset PYTHONPATH
    exec "$ISAAC_PYTHON" -B "$@"
  ' bash "$PWD" "$@"
}
run_perception -m unittest -v perception.test_perception
run_perception -m perception export \
  --archive "$ROOT" --scene S01 --out "$OUTDIR/S01-tracks.json"
```

`export` 仅读取封存的结果，使用 Python 3.10 标准库即可。核对 v1-test 提交、请求与抓取种子摘要、记录 SHA-256 以及实例完整性之后，导出第一组完整的观测。将该文件传给规划器的 `--tracks` 参数即可。也可用 `--frames 36` 指定前缀。候选只有 6、12、24、36 帧，不完整的前缀会报错，避免用后续观测补齐。默认策略 `d` 在 S01 使用 24 帧。`--policy b` 在 S01 使用 36 帧，与物理实验使用的观测一致。

* 策略 b 要求图像证据。策略 d 只对唯一缺项为彩色图像证据的候选开放 CAD 补证。要求至少 2 个视角、350 个支持点、拟合与保留像素上的误差均小于 6 mm、模型间差距至少 8 mm。证据名为 `cad_multiview`。
* 规划器只接收匿名实例与证据。误差、视角与把手一致性在规划端还会再次检查。每份交接记录均包含 `physical_execution_authorized=false`。

## 重算位姿与局部复测

以下命令也使用既有数据。运行前按项目 README 约定隔离临时目录和缓存，并设置上节的环境变量。基础依赖为 NumPy、SciPy 和 OpenCV。多视角细化另需 Open3D。CAD 在 `$G2_MODEL_ROOT/object_assets/`，目录清单在 `$BENCH/fixtures/object_catalog.json`。这些资产不随仓库分发。

```bash
run_perception -m perception refine \
  --archive "$ROOT" --scene S01 --out "$OUTDIR/S01-refined.json"

run_perception -m perception local \
  --trial "$ROOT/results/bkexp_s01t8i3" --phase post_scan \
  --out "$OUTDIR/S01-T08-post.json"
```

`refine` 从冻结的 `results/bkfitS01b/` 读取上游分类、初始几何拟合和多视角帧索引，同时读取 `results/bkrgbS01b/S01/` 的标定深度、`results/bkinput01/`、`results/symmetry01/` 以及归档的 `src/basket_v1/.../basket_test/grasp_seed.json`。其他房间用相同命名。它不会重新采集、调用检测模型或读取仿真目标位姿。

1. `bk_track.bind` 在 8 cm 门限内求解线性分配，拒绝冲突。局部编号只在同一静态场景内跨观测前缀关联。
2. `yaw.py` 使用 Open3D 对观测射线和 CAD 计算深度残差。同一视角的拟合像素和验证像素按固定规则分开，验证像素不能视为独立的新视角。
3. `joint.py` 对仍有多解的实例进行点到平面配准，联合优化 XYZ 与偏航角。`vote.py` 保留难以区分的对称解。`bk_track.pose` 比较双手把手位置，必要时标明左右可交换或要求补看。此处假定篮子直立，不能代表任意物体的六自由度估姿。
4. `local` 读取试验目录的 `plan.json`、`pre_scan/` 或 `post_scan/` 内的 `v00.npz`、`v01.npz`。每帧含 `depth_m`、`K`、`eye`、`camera_to_world`。按预测朝向裁剪点云，再用两个俯角独立拟合、相互复核。位置分歧须小于 15 mm，轴向分歧须小于 5°，同时要求类别和表面覆盖一致。请读 JSON 的 `accepted` 与 `status`。正常写出拒绝结果也会以零退出。

## 可选的图像证据检查

`rgb` 基于 `bkobsS01b` 里已有的 `geo/`、`sixd/`、`geometry/` 和 `frames/` 复核单个观测前缀。它可以独立检查 Grounding DINO、CLIP 裁剪、前景掩码 CLIP 和可选的两套颜色 CNN 输出。产物是 `review.json` 和各类中间证据。历史几何候选恢复、图像训练和整批采集在此入口之外。该命令不会替换 `refine` 依赖的封存测量。

```bash
run_perception -m perception rgb \
  --observations "$ROOT/results/bkobsS01b" --stream S01_24 \
  --color "$ROOT/results/color01" --gpu 0 --out "$OUTDIR/S01-rgb"
```

此可选入口需要空闲 CUDA 设备、PyTorch、Transformers、Pillow、safetensors，以及 `$HF_HOME/hub` 中已下载的 `IDEA-Research/grounding-dino-base` 和 `openai/clip-vit-base-patch32`。只读取本地快照。颜色网络从 `--color` 目录读取 `protocol.json` 和通过文件摘要检查的 safetensors，省略该参数会跳过 CNN。发布整理期间未启动 GPU 推理、相机采集或新仿真。
