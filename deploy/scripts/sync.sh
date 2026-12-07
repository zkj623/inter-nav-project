#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo 'Usage: bash deploy/scripts/sync.sh HOST /absolute/project/path [--apply]' >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
remote_host="$1"
remote_path="$2"
shift 2
if [[ ! "$remote_host" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ || ! "$remote_path" =~ ^/[a-zA-Z0-9_./-]+$ ]]; then
    echo 'Use an SSH host and absolute path without spaces or shell characters.' >&2
    exit 2
fi
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
apply=false
while (( $# )); do
    case "$1" in
        --apply) apply=true ;;
        *) usage ;;
    esac
    shift
done

export RSYNC_RSH="${RSYNC_RSH:-ssh -o ConnectTimeout=5}"
destination="$remote_host:$remote_path/"
# A transferred Python module should get a fresh device mtime. Restoring its
# old timestamp can leave a same-size, timestamp-based .pyc valid on restart.
options=(-acz --no-times --delay-updates --itemize-changes)
list_options=(--ignore-missing-args --from0 --exclude=.git/ --exclude=.venv-deploy/ --exclude=__pycache__/)
if [[ "$apply" == false ]]; then
    options+=(--dry-run)
    echo "预览同步到 $destination"
fi
work_dir="$(mktemp -d)"
trap 'rm -rf -- "$work_dir"' EXIT
manifest="$work_dir/files"
source_info="$work_dir/.deploy-source.json"
default_robot=deploy/configs/robot.yaml
pathspec=()
if [[ -L "$repo_dir/$default_robot" ]]; then
    # The link selects a device's default. Its target YAML syncs with the code.
    pathspec+=(":(exclude)$default_robot")
fi
git -C "$repo_dir" ls-files -co --exclude-standard -z -- "${pathspec[@]}" > "$manifest"
# A working-tree cleanup can remove tracked files before the next commit.
rsync "${options[@]}" "${list_options[@]}" --files-from="$manifest" "$repo_dir/" "$destination"
if [[ -L "$repo_dir/$default_robot" ]]; then
    changes=$(rsync "${options[@]}" --ignore-existing --relative --out-format='%i' "$repo_dir/./$default_robot" "$destination")
    if [[ "$changes" == *'L+++++++++'* ]]; then
        echo "初始化默认配置链接 $default_robot"
        printf '%s\0' "$default_robot" >> "$manifest"
    fi
fi
if [[ "$apply" == true ]]; then
    different=$(rsync -cln --out-format='%n' "${list_options[@]}" --files-from="$manifest" "$repo_dir/" "$destination")
    if [[ -n "$different" ]]; then
        printf '内容复核失败，请重新同步以下文件：\n%s\n' "$different" >&2
        exit 1
    fi
fi

python3 - "$repo_dir" "$source_info" <<'META'
import json
from pathlib import Path
import subprocess
import sys
repo, output = sys.argv[1:]
commit = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
dirty = bool(subprocess.check_output(['git', '-C', repo, 'status', '--porcelain'], text=True).strip())
Path(output).write_text(json.dumps({'source_commit': commit, 'dirty_worktree': dirty}, indent=2))
META
rsync "${options[@]}" "$source_info" "$destination"
if [[ "$apply" == true ]]; then
    echo "同步完成，已按本地文件内容复核代码和配置。目标为 $destination"
else
    echo '预览完成。执行同一命令并加上 --apply 即可同步。'
fi
