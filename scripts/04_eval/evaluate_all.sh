#!/usr/bin/env bash
# Orchestration only. Model endpoints are supplied by the experiment owner.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python -m sql_agent_rl.evaluation.plan "$@"
