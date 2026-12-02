#!/usr/bin/env bash
# Print stage log paths to stdout for copy-paste after DVC stages complete.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  print_stage_logs.sh --file <path>
  print_stage_logs.sh --split <stdout-path> <stderr-path>
  print_stage_logs.sh --patterns <stdout-pattern> <stderr-pattern> [extra-path...]
EOF
}

case "${1:-}" in
  --file)
    echo "Log file: ${2:?}"
    ;;
  --split)
    echo "Stdout: ${2:?}"
    echo "Stderr: ${3:?}"
    ;;
  --patterns)
    echo "Stdout pattern: ${2:?}"
    echo "Stderr pattern: ${3:?}"
    shift 3
    for extra in "$@"; do
      echo "Log file: ${extra}"
    done
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
