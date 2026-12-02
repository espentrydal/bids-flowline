#!/usr/bin/env bash
# Backend dispatch for DVC dicom2bids stages.
#
# A drop-in shim for `qsub -sync y ...`: stages call this instead of `qsub`
# directly so the same dvc.yaml reproduces on SGE clusters and on local hosts
# (workstations, laptops) that have no `qsub`.
#
#   scripts/sge/submit_stage.sh [qsub options] <script.sge> [script args...]
#
# Backend selection via environment variables or params/active_host.yaml:
#   FLOWLINE_BACKEND=auto|qsub|local        (default: auto)
#   FLOWLINE_QSUB_ALLOWED_HOSTS=<csv>       (default: "", local backend)
#   FLOWLINE_ALLOCATED_CPUS=<n>             (local backend; default: MAX_CPUS, capped
#                                        at nproc). Exported as NSLOTS, which the
#                                        jobscripts already read for thread and
#                                        job counts. MAX_CPUS defaults to 4.
#
#   auto  -> qsub only when `qsub` exists AND `hostname -s` is allow-listed;
#            otherwise local.
#   qsub  -> exec `qsub` with the original args unchanged (so `-sync y` keeps
#            blocking and propagates the job exit code to DVC).
#   local -> run the jobscript with `bash` under `nice -n 19` (without `ionice` so
#            network filesystems stay supported). The `#$`
#            directives are plain comments, so each .sge file is a valid bash
#            script. A `-o <path>` is honoured by redirecting combined
#            stdout/stderr there (the jobscripts use SGE `-j y`); other qsub
#            options are ignored.
#
# Optional host defaults: if `params/active_host.yaml` exists and an env var
# above is unset, top-level `flowline_backend`, `flowline_qsub_allowed_hosts`, and
# `limits.max_cpus` (or top-level `max_cpus`, matching preprocessing host
# profiles) are read before falling back to built-in defaults.
set -euo pipefail

_host_top_key() {
  local key="$1" file="params/active_host.yaml"
  [[ -f "$file" ]] || return 1
  awk -v k="$key" '
    $0 ~ "^" k ":[[:space:]]*" {
      sub(/^[^:]*:[[:space:]]*/, "")
      sub(/[[:space:]]*#.*$/, "")
      gsub(/^["'\'']|["'\'']$/, "")
      gsub(/[[:space:]]+$/, "")
      if (length($0) > 0) { print; exit 0 }
    }
  ' "$file"
}

_host_limits_max_cpus() {
  local file="params/active_host.yaml"
  [[ -f "$file" ]] || return 1
  awk '
    /^limits:[[:space:]]*(#.*)?$/ { in_limits=1; next }
    /^[^[:space:]#]/ { in_limits=0 }
    in_limits && /^[[:space:]]+max_cpus:[[:space:]]*/ {
      sub(/^[^:]*:[[:space:]]*/, "")
      sub(/[[:space:]]*#.*$/, "")
      gsub(/^["'\'']|["'\'']$/, "")
      gsub(/[[:space:]]+$/, "")
      if (length($0) > 0) { print; exit 0 }
    }
  ' "$file"
}

if [[ -z "${FLOWLINE_BACKEND:-}" ]]; then
  FLOWLINE_BACKEND="$(_host_top_key flowline_backend || true)"
fi
if [[ -z "${FLOWLINE_QSUB_ALLOWED_HOSTS:-}" ]]; then
  FLOWLINE_QSUB_ALLOWED_HOSTS="$(_host_top_key flowline_qsub_allowed_hosts || true)"
fi
if [[ -z "${MAX_CPUS:-}" ]]; then
  MAX_CPUS="$(_host_limits_max_cpus || _host_top_key max_cpus || true)"
fi

FLOWLINE_BACKEND="${FLOWLINE_BACKEND:-auto}"
FLOWLINE_QSUB_ALLOWED_HOSTS="${FLOWLINE_QSUB_ALLOWED_HOSTS:-}"
MAX_CPUS="${MAX_CPUS:-4}"

host_in_csv() {
  local host="$1" csv="$2" normalized
  normalized=",${csv// /},"
  [[ "$normalized" == *",${host},"* ]]
}

# Sets global BACKEND (qsub|local); exits on misconfiguration.
resolve_backend() {
  local host has_qsub=0
  host="$(hostname -s 2>/dev/null || hostname)"
  if command -v qsub >/dev/null 2>&1; then has_qsub=1; fi
  case "$FLOWLINE_BACKEND" in
    auto)
      if (( has_qsub )) && host_in_csv "$host" "$FLOWLINE_QSUB_ALLOWED_HOSTS"; then
        BACKEND=qsub
      else
        BACKEND=local
      fi
      ;;
    qsub)
      (( has_qsub )) || { echo "submit_stage: FLOWLINE_BACKEND=qsub but qsub is not on PATH (host=$host)." >&2; exit 127; }
      BACKEND=qsub
      ;;
    local)
      BACKEND=local
      ;;
    *)
      echo "submit_stage: invalid FLOWLINE_BACKEND='$FLOWLINE_BACKEND' (use auto|qsub|local)." >&2
      exit 2
      ;;
  esac
}

resolve_backend
echo "submit_stage: backend=${BACKEND} host=$(hostname -s 2>/dev/null || hostname) (FLOWLINE_BACKEND=${FLOWLINE_BACKEND})" >&2

if [[ "$BACKEND" == "qsub" ]]; then
  exec qsub "$@"
fi

# Local: strip qsub options, find the jobscript and its args, honour -o.
OUT=""
SCRIPT=""
SCRIPT_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|-e) OUT="$2"; shift 2 ;;
    -pe) shift 3 ;;                         # e.g. "-pe smp 4"
    -sync|-N|-q|-l|-j|-t|-tc|-P) shift 2 ;; # single-value qsub options
    -cwd|-V|-terse) shift ;;                # flag-only qsub options
    --) shift; SCRIPT="$1"; shift; SCRIPT_ARGS=("$@"); break ;;
    -*) shift ;;                            # unknown option: skip defensively
    *) SCRIPT="$1"; shift; SCRIPT_ARGS=("$@"); break ;;
  esac
done

if [[ -z "$SCRIPT" ]]; then
  echo "submit_stage: no jobscript found in arguments" >&2
  exit 2
fi

# SGE sets NSLOTS from `-pe smp N`; nothing sets it locally, so the jobscripts
# would fall back to their single-slot defaults.
HOST_CPUS="$(nproc 2>/dev/null || echo 1)"
CPUS="${FLOWLINE_ALLOCATED_CPUS:-$MAX_CPUS}"
if [[ ! "$CPUS" =~ ^[0-9]+$ ]]; then
  echo "submit_stage: invalid CPU count '$CPUS' (expected a positive integer)." >&2
  exit 2
fi
if (( CPUS > HOST_CPUS )); then CPUS="$HOST_CPUS"; fi
if (( CPUS < 1 )); then CPUS=1; fi
export NSLOTS="$CPUS"
export FLOWLINE_ALLOCATED_CPUS="$CPUS"
echo "submit_stage: cpus=${CPUS} (host=${HOST_CPUS}, MAX_CPUS=${MAX_CPUS})" >&2

if [[ -n "$OUT" ]]; then
  mkdir -p "$(dirname "$OUT")"
  nice -n 19 bash "$SCRIPT" "${SCRIPT_ARGS[@]}" >"$OUT" 2>&1
else
  nice -n 19 bash "$SCRIPT" "${SCRIPT_ARGS[@]}"
fi
