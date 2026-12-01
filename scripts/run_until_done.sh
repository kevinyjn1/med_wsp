#!/usr/bin/env bash
# Run a resumable job, and start it again when it ended itself because the disk ran low (exit code 75, from
# wsp.machine.stop_when_disk_is_low). The swap such a job caused is given back within minutes, so the script
# waits before each new attempt.
#
# Usage: scripts/run_until_done.sh <attempts> <command> [arguments...]
set -u
attempts=$1
shift
for ((attempt = 1; attempt <= attempts; attempt++)); do
  "$@"
  code=$?
  if [[ $code -ne 75 ]]; then
    exit "$code"
  fi
  echo "[$(date +%H:%M:%S)] attempt $attempt of $attempts ended on low disk; next attempt in 5 minutes" >&2
  sleep 300
done
exit 75
