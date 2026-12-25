# Source only from a private, fresh Linux data volume with authorized resources.
# Set G2_RUNTIME_ROOT, SHARE, PRE and G2_SCENES first. Do not use the frozen results tree.
: "${G2_RUNTIME_ROOT:?parent of inter-nav-results}" "${SHARE:?shared assets and runtime}"
: "${PRE:?planner workspace}" "${G2_SCENES:?basket benchmark runtime directory}"
export LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
test "$(stat -c %d "$LAB")" != "$(stat -c %d /)" || return 91
export PRE SHARE G2_SCENES
export PY="$SHARE/envs/isaaclab/bin/python"
export CODE="$LAB/src/learning/research/rsi/g2_sim/interaction_learning"
export PLAN="$LAB/src/planning/research/rsi/g2_sim/task_planning"
export B="$G2_RUNTIME_ROOT"
export TR="$B/inter-nav-results/g2-act-threecam-20261124"
export O="$B/inter-nav-results/g2-policy-overnight-20261124"
export X="$TR/woven_xy90_20261217_v1/xyact_20261217_2230"
export RES="$LAB/results"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$LAB/state/tmp" TEMP="$LAB/state/tmp" TMP="$LAB/state/tmp" XDG_CACHE_HOME="$LAB/state/cache"
test -f "$CODE/records/basket_trials.csv" && test -s "$PY" || return 92
