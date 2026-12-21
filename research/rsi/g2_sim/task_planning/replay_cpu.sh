#!/usr/bin/env bash
# Replay on the original data volume. No image capture, GPU simulation or model training.
set -euo pipefail
umask 027

usage() {
    printf '%s\n' 'Usage: bash replay_cpu.sh /absolute/path/to/inter-nav-g2-20261220 [S01-T08|S01|all]' >&2
    exit 2
}

[[ $# -ge 1 && $# -le 2 && "$1" == /* ]] || usage
workspace=$(cd -- "$1" && pwd -P)
module=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scope=${2:-S01-T08}
[[ "$scope" =~ ^(all|S0[1-7](-T(0[1-9]|10))?)$ ]] || usage
[[ -f "$workspace/scripts/disk.sh" && -d "$workspace/results/bcpt07/cpu" ]] || {
    echo 'Missing data-disk workspace or sealed CPU inputs.' >&2
    exit 1
}
[[ "$(stat -c %d "$workspace")" != "$(stat -c %d /)" ]] || {
    echo 'A separate data volume is required.' >&2
    exit 1
}

# Let the archived wrapper mount the system read-only, redirect /tmp, and select Python.
exec bash "$workspace/scripts/disk.sh" bash -euo pipefail -s -- "$module" "$scope" <<'REPLAY'
module=$1
scope=$2
cd "$module"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_dir=$(mktemp -d "$ROOT/results/planning-replay.XXXXXXXX")
printf 'Output directory: %s\n' "$run_dir"
args=(--bundle "$ROOT/results/bcpt07/cpu" --body --out "$run_dir/out")
case "$scope" in
    all) ;;
    *-T*) args+=(--task "$scope") ;;
    *) args+=(--scene "$scope") ;;
esac
"$ISAAC_PYTHON" -B cpu/basket.py "${args[@]}"
"$ISAAC_PYTHON" -B -S verify.py --replay "$run_dir/out"
REPLAY
