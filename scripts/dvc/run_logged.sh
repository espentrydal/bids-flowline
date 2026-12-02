#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} != "--log" || $# -lt 4 || ${3:-} != "--" ]]; then
  echo "usage: run_logged.sh --log <path> -- <command> [args...]" >&2
  exit 2
fi
log_file=$2
shift 3
mkdir -p "$(dirname "$log_file")"
set +e
nice -n 19 "$@" 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}
set -e
bash "$(dirname "$0")/print_stage_logs.sh" --file "$log_file"
exit "$status"
