#!/usr/bin/env bash
set -euo pipefail
export CACHE_SLOT=stations
exec bash "$(dirname "$0")/disk.sh" "$@"
