#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
scope="all"

case "${1:-}" in
  "")
    ;;
  --scope)
    if [[ $# -ne 2 ]]; then
      echo "--scope requires one value" >&2
      exit 2
    fi
    scope="$2"
    ;;
  -h|--help)
    cat <<'EOF'
Usage: scripts/run_tests.sh [--scope <all|invariants|dicom2bids>]
EOF
    exit 0
    ;;
  *)
    echo "Unknown argument: $1" >&2
    exit 2
    ;;
esac

cd "${REPO_ROOT}"

case "${scope}" in
  all)
    pixi run -e test-dicom2bids python -m ruff check \
      --config packages/dicom2bids/pyproject.toml \
      packages/dicom2bids/src packages/dicom2bids/tests \
      packages/datasets/src packages/datasets/tests \
      templates/adapter-plugin/src templates/adapter-plugin/tests \
      scripts tests
    pixi run -e test-dicom2bids python -m pytest -q tests packages/dicom2bids/tests packages/datasets/tests
    ;;
  invariants)
    pixi run -e test-dicom2bids python -m pytest -q tests packages/datasets/tests
    ;;
  dicom2bids)
    pixi run -e test-dicom2bids python -m pytest -q packages/dicom2bids/tests
    ;;
  *)
    echo "Unknown scope: ${scope}" >&2
    exit 2
    ;;
esac
