#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
export ROOT="$PWD"
source env/setup.sh
export PYTHONPATH="$ROOT/general/r02:$ROOT/scripts/family1:$ROOT/scripts:$ROOT/src/basket_v1/research/benchmarks/interactive_nav_v02/g2_navigation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$ISAAC_PYTHON" -Bu general/r02_nav10/watch.py
