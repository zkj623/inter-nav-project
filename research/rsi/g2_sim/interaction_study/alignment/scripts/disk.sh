#!/usr/bin/env bash
# Per-job mount namespace. Only the project (and GPU/devices) is writable.
set -euo pipefail
umask 027
ulimit -c 0
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export ROOT
cd "$ROOT"
[[ "$ROOT" == "${LAB:?source scripts/runtime.sh first}" && -O "$ROOT" && "$(stat -c %d "$ROOT")" != "$(stat -c %d /)" ]] || { echo 'Data disk required'; exit 91; }
S="$ROOT/state"
if [[ "${CACHE_SLOT:-}" == stations ]]; then
  S="$S/stations"
  export TORCHINDUCTOR_CACHE_DIR="$S/torchinductor"
fi
mkdir -p "$S"/{tmp,vartmp,cache,logs,config,home,torch,xdg_data,xdg_state,runtime,matplotlib,shader,cuda,optix,pycache,omnilogs}
chmod 700 "$S/home" "$S/tmp" "$S/runtime"
export HOME="$S/home" TMPDIR="$S/tmp" TMP="$S/tmp" TEMP="$S/tmp"
export XDG_CACHE_HOME="$S/cache" XDG_CONFIG_HOME="$S/config" XDG_DATA_HOME="$S/xdg_data" XDG_STATE_HOME="$S/xdg_state" XDG_RUNTIME_DIR="$S/runtime"
export TORCH_HOME="$S/torch" PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$S/cuda" OPTIX_CACHE_PATH="$S/optix" MPLCONFIGDIR="$S/matplotlib" __GL_SHADER_DISK_CACHE_PATH="$S/shader" PIP_CACHE_DIR="$S/cache/pip" NUMBA_CACHE_DIR="$S/cache/numba"
export PYTHONNOUSERSITE=1
source scripts/setup.sh
OMNI="$INTERNAV_SHARE/envs/isaaclab/lib/python3.10/site-packages/omni"
flags=(--ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$ROOT" "$ROOT" --bind "$S/tmp" /tmp --bind "$S/vartmp" /var/tmp --chdir "$ROOT")
if [[ -d "$OMNI/logs" ]]; then flags+=(--bind "$S/omnilogs" "$OMNI/logs"); fi
if [[ -d "$OMNI/cache" ]]; then
  slot="${CACHE_SLOT:-main}"
  [[ "$slot" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 92
  mkdir -p "$S/omnicache/$slot"
  flags+=(--bind "$S/omnicache/$slot" "$OMNI/cache")
fi
# PER_RUN: only our workspace is writable. Remap the trial output prefix inside this job.
if [[ -n "${G2_JOB:-}" ]]; then
  [[ "$G2_JOB" =~ ^[a-z0-9_]+$ && "$ROOT" == "$LAB" && -d "$ROOT/results/$G2_JOB/trials" ]]
  [[ "$TR" == "${B:?}"/inter-nav-results/g2-act-threecam-20261124 ]]
  flags+=(--bind "$ROOT/results/$G2_JOB/trials" "$TR/policy_trials" --ro-bind "$ROOT/env/act_safe_load.py" "$X/act_policy_server.py")
fi
if [[ "${G2_PLACEMENT:-}" == custom ]];then
  test -r "$ROOT/results/$G2_JOB/init/basket_woven.json"
  flags+=(--ro-bind "$ROOT/results/$G2_JOB/init" "$TR/woven_xy90_20261217_v1/plans/xy17_w_002")
fi
exec bwrap "${flags[@]}" -- "$@"
