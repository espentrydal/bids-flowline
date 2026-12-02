#!/usr/bin/env bash
# Refuse to compress a BIDS tree the validator did not pass.
#
# Compress stages depend on the validator report *file*, so DVC only ever
# checked that a report existed -- never what it said. A report left behind by
# a failed validate therefore satisfied the dependency, and the archive set was
# published unvalidated. That is not hypothetical: it is how an early
# multi-site archive set came to be compressed without a validator ever having
# run.
#
# This reads the verdict. Call it from a compress stage's cmd before the
# archiving job is submitted.
set -euo pipefail

report="${1:?usage: require_valid_bids_report.sh <bids-validator-report.json>}"

if [[ ! -f "${report}" ]]; then
  echo "Refusing to compress: no validator report at ${report}" >&2
  exit 1
fi

# jq is the repo's JSON tool and is already required by the validate stages.
# `.valid // "missing"` would be wrong: jq's // treats false as empty, so a
# genuine `"valid": false` would be reported as missing. tostring keeps it.
outcome=$(jq -r 'if has("outcome") then .outcome | tostring else "missing" end' "${report}")
valid=$(jq -r 'if has("valid") then .valid | tostring else "missing" end' "${report}")

if [[ "${outcome}" != "valid" || "${valid}" != "true" ]]; then
  echo "Refusing to compress: ${report} reports outcome=${outcome} valid=${valid}" >&2
  echo "Run the validate stage and fix the errors before compressing." >&2
  # Surface the error codes so the failure is actionable from the stage log.
  jq -r '
    [.report.issues.issues[]? | select(.severity == "error") | .code]
    | group_by(.) | map({code: .[0], count: length}) | sort_by(-.count)
    | .[]? | "  \(.count)  \(.code)"
  ' "${report}" >&2 || true
  exit 1
fi

echo "Validator report ${report}: outcome=valid, proceeding to compress."
