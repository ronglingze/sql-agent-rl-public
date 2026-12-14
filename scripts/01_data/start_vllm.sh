#!/usr/bin/env bash
# Official vLLM launcher. Override defaults through environment variables.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
revision="$(python -c 'from sql_agent_rl.revisions import BASE_REVISION; print(BASE_REVISION)')"
prefix=()
case "${VLLM_PREFIX_CACHING:-1}" in
  1) prefix+=(--enable-prefix-caching) ;;
  0) prefix+=(--no-enable-prefix-caching) ;;
  *) echo "VLLM_PREFIX_CACHING must be 0 or 1" >&2; exit 2 ;;
esac
exec vllm serve Qwen/Qwen3.5-4B \
  --revision "$revision" --tokenizer-revision "$revision" \
  --tensor-parallel-size "${VLLM_TP_SIZE:-1}" \
  --data-parallel-size "${VLLM_DP_SIZE:-2}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}" \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-16}" \
  --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS:-2048}" \
  --host "${VLLM_HOST:-127.0.0.1}" --port "${VLLM_PORT:-8000}" \
  "${prefix[@]}" "$@"
