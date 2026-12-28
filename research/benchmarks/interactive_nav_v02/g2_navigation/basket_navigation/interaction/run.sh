#!/usr/bin/env bash
set -euo pipefail
group=$1; tid=$2; gpu=$3; tag=$4; action=${5:-run}
[[ $group =~ ^[a-z][a-z0-9]+$ && $tid =~ ^S(0[1-9]|10)-T0[1-8]$ && $gpu =~ ^[0-7]$ && $tag =~ ^[a-z0-9]{2,16}$ ]]
cd "$ROOT"
A="$ROOT/agents/vision";src="$ROOT/general/$group"
scenes=("$ROOT/results/bkrt_${tid}_"[23]0)
[[ ${#scenes[@]} -ge 1 ]] 
export G2_GPU=$gpu G2_TASK_ID=$tid G2_OUT="$A/runs/bkexp_$tag" G2_RT="${scenes[-1]}"
export PLAN_NAME="$group/$tid" BK_DRIVE=ideal_torso G2_TEST_MODE=fixed
export PYTHONPATH="$src:$ROOT/scripts/family1:$ROOT/scripts:$ROOT/src/basket_v1/research/benchmarks/interactive_nav_v02/g2_navigation:${PYTHONPATH:-}"
grade="$A/runs/bkgrade_$tag"
test ! -e "$G2_OUT"
test ! -e "$grade"
test -f "$A/multi/$PLAN_NAME/summary.json"
sha256sum --check --quiet "$G2_RT/inputs.sha256"
sha256sum --check --quiet "$G2_RT/bound.sha256"
if [[ "$action" == check ]];then
    "$ISAAC_PYTHON" -B -c 'from binding import *;from bk_source import verify;verify();p,m=check_bundle(MULTI/os.environ["PLAN_NAME"],Path(os.environ["G2_RT"]));print("CHECKED",p["task"])'
    exit
fi
"$ISAAC_PYTHON" -B "$src/binding.py"
cp "$src"/{controller,binding,stage_audit,grade,relay,resume,wrist}.py "$G2_OUT/"
if [[ -e "$src/pivotlib.py" ]]; then cp "$src/pivotlib.py" "$G2_OUT/"; fi
cp "$src"/{tile_routes2.py,floor_paths.py,carpets.json} "$G2_OUT/"
cp -r "$src/geodata" "$G2_OUT/geodata"
cp "$ROOT/kit/physics.kit" "$G2_OUT/"
for k in bk_staged bk_geometry bk_paths bk_core live_depth v1_case_graph v1_s10_graph refine_exit;do cp "scripts/$k.py" "$G2_OUT/";done
cp scripts/family1/{bk_local2,chair_track,perception}.py "$G2_OUT/"
sha256sum "$G2_OUT"/geodata/* "$G2_OUT/carpets.json" "$G2_OUT/physics.kit" "$G2_OUT"/*.py "$G2_OUT/manifest.json" "$G2_OUT/step0"/{plan.json,motion.json,layers.npz,bound.json} "$G2_RT"/{bound.sha256,inputs.sha256} >"$G2_OUT/inputs.sha256"
export PYTHONPATH="$G2_OUT:$PYTHONPATH"
"$ISAAC_PYTHON" -B -u "$G2_OUT/controller.py" >"$G2_OUT/run.log" 2>&1
test -s "$G2_OUT/result.json"
"$ISAAC_PYTHON" -B -u "$G2_OUT/grade.py" "$G2_OUT" "$grade"
