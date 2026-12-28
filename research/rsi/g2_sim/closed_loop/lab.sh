#!/usr/bin/env bash
# Use the existing lab's data-only sandbox. The wrapper never starts a batch or changes another job.
set -euo pipefail
umask 027
ulimit -c 0
: "${G2_WORKSPACE:?Set G2_WORKSPACE to the trusted experiment root on the data drive}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)"
data="$(realpath "$G2_WORKSPACE")"
[[ "$data" == "$G2_WORKSPACE" && "$(stat -c %d "$data")" != "$(stat -c %d /)" ]] || exit 91
[[ -f "$data/env/data.sh" ]] || { echo 'Missing lab env/data.sh' >&2; exit 92; }
# The outer interpreter stays in the checkout. Kit starts only for the explicit simulate command.
case "${1:-}" in
  lab-check) export FSLOT=cpu ;;
  simulate)
    : "${G2_GPU:?Choose one GPU for this simulation}"
    [[ "$G2_GPU" =~ ^[0-7]$ ]] || exit 93
    export FSLOT="gpu$G2_GPU"
    set -- "$@" --gpu "$G2_GPU"
    ;;
  *) echo 'usage: bash lab.sh lab-check | simulate --task TASK --new NAME [options]' >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$data/state/tmp" HOME="$data/state/home" XDG_CACHE_HOME="$data/state/cache"
exec bash "$data/env/data.sh" bash -euc '
    cd "$1"
    shift
    exec "$PY" -B -m research.rsi.g2_sim.closed_loop "$@"
' _ "$repo" "$@" --workspace "$data"
