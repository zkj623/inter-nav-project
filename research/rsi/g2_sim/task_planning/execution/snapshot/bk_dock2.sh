#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(stat -c %d /tmp)" != "$(stat -c %d .)" ]];then exec bash scripts/disk.sh bash scripts/bk_dock2.sh "$@";fi
gpu=$1;tid=$2;tag=$3;plan=$4;drive=$5;rt=${6:-01}
[[ "$gpu" =~ ^[0-7]$ && "$tid" =~ ^S(0[1-9]|10)-T0[1-8]$ && "$tag" =~ ^[a-z0-9]{2,16}$ && "$plan" =~ ^bkstage[a-z0-9]+$ && "$drive" =~ ^(urdf|ideal_torso)$ && "$rt" =~ ^[0-9]{2}$ ]]
export G2_GPU=$gpu G2_TASK_ID=$tid G2_OUT="$ROOT/results/bkexp_$tag" G2_RT="$ROOT/results/bkrt_${tid}_$rt"
export PLAN_NAME=$plan BK_DRIVE=$drive G2_TEST_MODE=fixed
export PYTHONPATH="$ROOT/scripts:$ROOT/src/basket_v1/research/benchmarks/interactive_nav_v02/g2_navigation:${PYTHONPATH:-}"
test ! -e "$G2_OUT"
test -f "results/$plan/plan.json"
sha256sum --check --quiet "$G2_RT/inputs.sha256"
sha256sum --check --quiet "$G2_RT/bound.sha256"
"$ISAAC_PYTHON" -B - <<'PY'
from pathlib import Path
from v1_release import R,ROOT,sha,read
from bk_source import verify,B,C
import os
verify()
d=R/os.environ['PLAN_NAME']
q=read(d/'plan.json');assert __debug__ and not q['physical_execution_authorized']
assert q['release']==C and q['task']==os.environ['G2_TASK_ID'] and q['scene']==q['task'][:3]
assert q['grid']==sha(d/'layers.npz')and q['estimate']==sha(R/q['source'])
assert q['code']==sha(ROOT/'scripts/bk_staged.py') and sha(d/'plan.json')==read(d/'summary.json')['chosen']
assert q['triangle_screen']==sha(R/'bkfk03/summary.json')
m=read(R/'bkseed02/summary.json')
assert q['motion']==sha(R/'bkseed02/motion.json')==m['files']['motion.json']
assert m['origin']==sha(B/'basket_test/grasp_seed.json')
assert m['standby']==sha(Path(os.environ['G2_RT'])/'pose.json')
print('BASKET_INPUTS',q['task'],q['key'],q['orientation'],os.environ['BK_DRIVE'])
PY
mkdir "$G2_OUT"
cp "results/$plan/plan.json" "results/$plan/layers.npz" results/bkseed02/motion.json "$G2_OUT/"
cp scripts/bk_dock2.py "$G2_OUT/controller.py"
for k in bk_staged bk_geometry bk_paths bk_core live_depth bk_local2 chair_track perception v1_case_graph v1_s10_graph refine_exit;do cp "scripts/$k.py" "$G2_OUT/";done
sha256sum "$G2_OUT"/*.py "$G2_OUT"/{plan.json,motion.json,layers.npz} "$G2_RT"/{bound.sha256,inputs.sha256} >"$G2_OUT/inputs.sha256"
"$ISAAC_PYTHON" -B -u "$G2_OUT/controller.py" > "$G2_OUT/run.log" 2>&1
test -s "$G2_OUT/result.json"
echo 'LIFT TRIAL STORED' "$tag"
if [[ -s scripts/bk_dock2_grade.py ]];then "$ISAAC_PYTHON" -B -u scripts/bk_dock2_grade.py "$G2_OUT" "$ROOT/results/bkgrade_$tag";fi
