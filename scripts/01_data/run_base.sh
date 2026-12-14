#!/usr/bin/env bash
# Full Base rollout; run inside screen with sql-rl activated.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export ALLOW_LARGE="${ALLOW_LARGE:-1}"
export NUM_TASKS="${NUM_TASKS:-6067}"
export MAX_CONCURRENT_TASKS="${MAX_CONCURRENT_TASKS:-8}"
export MAX_CONCURRENT_ROLLOUTS="${MAX_CONCURRENT_ROLLOUTS:-32}"

run_root="${RUN_ROOT:-runs/sft-full}"
log_file="${LOG_FILE:-logs/sft-base.log}"
mkdir -p "$(dirname "$log_file")"

bash scripts/01_data/build_sft.sh base "$run_root" 2>&1 | tee -a "$log_file"
