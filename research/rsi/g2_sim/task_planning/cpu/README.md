# 编织篮 CPU 上层规划

程序读取静态房间地图和定位后的匿名篮子观测，输出需要移动的对象、顺序、候选落点、底盘路径及姿态筛查结果。推理仅用 CPU，无需 Isaac Sim、GPU、外部服务或机器人。程序不生成控制指令，所有任务均保留 `physical_execution_authorized=false`。

## 环境与无数据示例

在本目录运行。验证环境为 Linux、Python 3.10.19、NumPy 1.26.0、SciPy 1.11.2、OpenCV 4.11.0。使用安装了这三个库的 Python 3.10 环境即可。下文的 `python` 表示该环境的解释器。不要启用 `-O`，代码使用运行时断言。

```bash
python -B tests.py
python -B basket.py --demo
```

第一条在合成输入上运行 32 项检查。第二条在内存中创建两个相邻房间和三个长方体，通过真实的二维搜索代码选出阻塞门洞的 B01。样例观测和检测标签均为人工构造，无需下载资源，不会写入文件。该示例没有机器人模型，不能用于报告基准成绩。

## 七房间复现

原始 CPU 包在项目数据盘的 `results/bcpt07/cpu/`，也可以从 `handoff-20261221/G2-Basket-S01-S07-stage.zip` 解压至数据盘。`--bundle` 指向内含 `sources.json` 和 `inputs/` 的目录。真实 CAD 网格、室内地图和观测留在获授权的服务器。仓库只包含对应的哈希清单 `inputs.sha256.json`。程序依次校验源记录、七间房的输入、篮子模型、抓取种子与运动包络，不加载包内的旧版 Python 脚本。

`ROOT` 是项目归档的绝对路径，必须指向单独挂载的数据盘。`--out` 需要此前不存在的目录，父目录必须已经存在。输出路径会解析符号链接，拒绝系统盘、程序目录内和输入目录内的位置。两个独立示例各自使用新名称。

```bash
: "${ROOT:?Set ROOT to the archive directory on the data volume}"
BUNDLE="$ROOT/results/bcpt07/cpu"
STAMP="$(date +%s)"
python -B tests.py --bundle "$BUNDLE"
python -B basket.py --bundle "$BUNDLE" --task S01-T08 --body \
  --out "$ROOT/results/review_one_$STAMP"

OUT="$ROOT/results/review_all_$STAMP"
python -B basket.py --bundle "$BUNDLE" --body --out "$OUT"
(cd .. && python -B -S verify.py --replay "$OUT")
```

`--scene S01` 可替代 `--task S01-T08` 以运行整间房。省略两者则运行 S01 至 S07 的 70 项任务。省略 `--body` 只做平面路径搜索。`../verify.py --replay` 面向带 `--body` 且使用原始观测的全量运行，检查固定的 70 行结果表摘要、计数、执行标志及输出文件哈希。历史清单覆盖旧代码和输入，新清单只校验数据。新版任务 JSON 的 `inputs.bundle` 因此会与历史记录不同。不同依赖版本可能改变浮点结果或等长路线的次序。

## 输入与输出

- `inputs/S01/request.json` 保存起点、起始朝向、终点与容差。`static.npz` 保存 3 cm 栅格和四层高度占用。`tracks.json` 保存匿名观测、可见视角、证据来源和姿态拟合误差。
- 可在 `--task` 或 `--scene` 下追加 `--tracks /path/to/tracks.json` 替换一间房的观测。采用 `basket-local/1` 格式、世界系 XYZ 米、Z 轴向上、偏航角用度。仅支持每间房三只同款直立篮子。若证据不足则输出 `rescan`。若输入夹带物体真值编号、停放标签或启用执行授权则拒绝。
- `tasks.csv` 列出各任务的候选顺序和下一步建议。`tasks/S01-T08.json` 包含平面路线 `projected`、独立姿态筛查 `pose_screen` 与力矩约束 `seed_guard`。`sensing/` 记录实例关联和观测质量，`summary.json` 汇总计数和哈希。

原始 S01–S07 记录经复算，70 项中有 63 项找到投影路线。满足单物体姿态筛查条件的 42 项中有 22 项可提出站位。平面搜索为放置位置预留九格、三个偏航角，共 27 种离散偏差的联合占用。姿态候选还需单独的驱动、碰撞和接触验证，不能直接下发。以上均为几何规划统计。
