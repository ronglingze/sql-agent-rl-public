#!/usr/bin/env bash
# Run the five data stages independently, or sequence them explicitly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

stage="${1:-}"
root="${2:-}"
case "$stage" in base|teacher|reconstruction|quality|selection|all) ;; *) echo "usage: $0 {base|teacher|reconstruction|quality|selection|all} RUN_ROOT" >&2; exit 2;; esac
[[ -n "$root" && $# == 2 ]] || { echo "specify a run root" >&2; exit 2; }
run_selection() {
  local opts=()
  [[ "${ALLOW_RETRYABLE:-0}" != 1 ]] || opts+=(--allow-retryable)
  python -m sql_agent_rl.sft.data.selection --quality-run "$root/quality" \
    --output "${SELECTION_OUTPUT:-$root/selection}" "${opts[@]}"
}
if [[ "$stage" == selection ]]; then
  run_selection
  exit 0
fi
if [[ -v LIMIT || -v WORKERS || -v DRAW_WORKERS ]]; then
  echo "Use NUM_TASKS, MAX_CONCURRENT_TASKS and MAX_CONCURRENT_ROLLOUTS instead of LIMIT, WORKERS and DRAW_WORKERS." >&2
  exit 2
fi
[[ "${ROLLOUTS_PER_TASK:-4}" == 4 ]] || { echo "ROLLOUTS_PER_TASK is fixed at 4 for this data protocol." >&2; exit 2; }
revision="$(python -c 'from sql_agent_rl.revisions import BASE_REVISION; print(BASE_REVISION)')"
model="${MODEL:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/$revision}"
common=(--train-file "${TRAIN_FILE:-data/bird/train-filtered.jsonl}"
        --split-manifest "${SPLIT_MANIFEST:-configs/data/cold-start-split.json}"
        --databases "${DATABASES:-data/bird/train/train_databases}"
        --tokenizer "$model")
num_tasks="${NUM_TASKS:-10}"
max_concurrent_tasks="${MAX_CONCURRENT_TASKS:-2}"
paid=()
[[ -z "${MAX_API_REQUESTS:-}" ]] || paid+=(--max-api-requests "$MAX_API_REQUESTS")
[[ "${PRIVATE_DIAGNOSTICS:-1}" != 0 ]] || paid+=(--no-private-diagnostics)
judge_backend="${JUDGE_BACKEND:-qwen}"
if [[ ( "$stage" == quality || "$stage" == all ) && "$judge_backend" == deepseek && -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "Set DEEPSEEK_API_KEY for quality-stage Judge calls." >&2
  exit 2
fi

run_stage() {
  local module="$1" output="$2"
  shift 2
  local resume=()
  [[ ! -f "$output/run.json" ]] || resume=(--resume)
  python -m "sql_agent_rl.$module" "${common[@]}" --max-concurrent-tasks "$max_concurrent_tasks" \
    --output "$output" "${resume[@]}" "$@"
  python - "$output/decisions.json" <<'PY'
import json
import sys
from pathlib import Path
details = json.loads(Path(sys.argv[1]).read_text())
if any(d.get("retryable") is not False for d in details):
    sys.exit("Stage has retryable tasks; resolve the error and rerun the same stage.")
PY
}

if [[ "$stage" == base || "$stage" == all ]]; then
  selection=()
  [[ -z "${DB_ID:-}" ]] || selection+=(--db-id "$DB_ID")
  [[ -z "${TASK_ID:-}" ]] || selection+=(--task-id "$TASK_ID")
  [[ "${ALLOW_LARGE:-0}" != 1 ]] || selection+=(--allow-large)
  run_stage sft.data.base "$root/base" --model "${SERVED_MODEL:-Qwen/Qwen3.5-4B}" \
    --endpoint "${ENDPOINT:-http://127.0.0.1:8000/v1/completions}" --num-tasks "$num_tasks" --max-concurrent-rollouts "${MAX_CONCURRENT_ROLLOUTS:-1}" "${selection[@]}"
fi
if [[ "$stage" == teacher || "$stage" == all ]]; then
  assisted=()
  [[ -z "${ENDPOINT:-}" ]] || assisted+=(--endpoint "$ENDPOINT")
  [[ -z "${MAX_CONCURRENT_ROLLOUTS:-}" ]] || assisted+=(--max-concurrent-rollouts "$MAX_CONCURRENT_ROLLOUTS")
  run_stage sft.data.assisted "$root/teacher" --base-run "$root/base" "${assisted[@]}"
fi
if [[ "$stage" == reconstruction || "$stage" == all ]]; then
  local_endpoint=()
  [[ -z "${ENDPOINT:-}" ]] || local_endpoint+=(--endpoint "$ENDPOINT")
  run_stage sft.data.reconstruction "$root/reconstruction" --base-run "$root/base" --teacher-run "$root/teacher" "${local_endpoint[@]}"
fi
if [[ "$stage" == quality || "$stage" == all ]]; then
  local_endpoint=()
  [[ -z "${ENDPOINT:-}" ]] || local_endpoint+=(--endpoint "$ENDPOINT")
  run_stage sft.data.quality "$root/quality" --base-run "$root/base" --teacher-run "$root/teacher" --reconstruction-run "$root/reconstruction" --judge-backend "$judge_backend" "${local_endpoint[@]}" "${paid[@]}"
fi

if [[ "$stage" == all ]]; then
  run_selection
fi
