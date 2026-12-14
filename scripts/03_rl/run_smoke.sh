#!/usr/bin/env bash
# Dual-GPU, 16K LoRA + flywheel engineering smoke test.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SMOKE_MODEL=${SMOKE_MODEL:-"$PWD/models/rl-smoke-base"}
EMBEDDING=${EMBEDDING:-"$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"}
POOL=${POOL:-runs/rl-pool-smoke}
EMA_SOURCE=${EMA_SOURCE:-runs/rl-assess-formal-test/flywheel}
RUN=${RUN:-runs/rl-lora-wheel-smoke-$(date +%Y%m%d-%H%M%S)-$$}
WHEEL_STATE="${RUN%/}-flywheel"
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.50}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

# train.py creates RUN itself. Keep the wheel in a separate, fresh directory.
if [[ -e "$RUN" || -L "$RUN" || -e "$WHEEL_STATE" || -L "$WHEEL_STATE" ]]; then
    echo "Run or flywheel directory already exists; choose a new RUN: $RUN" >&2
    exit 1
fi
if [[ ! -f "$EMA_SOURCE/initialized.json" || ! -f "$EMA_SOURCE/assessment-identity.json" || -e "$EMA_SOURCE/round-0.json" ]]; then
    echo "EMA_SOURCE must be a completed, untouched standalone assessment: $EMA_SOURCE" >&2
    exit 1
fi
if [[ ! -f "$SMOKE_MODEL/model.safetensors.index.json" || ! -f "$EMBEDDING/model.safetensors" || ! -f "$POOL/manifest.json" ]]; then
    echo "Missing model, embedding weights or pool manifest; check SMOKE_MODEL, EMBEDDING and POOL." >&2
    exit 1
fi
mkdir -p -- "$(dirname "$WHEEL_STATE")"
mkdir -m 700 -- "$WHEEL_STATE"
cp -a -- "$EMA_SOURCE/." "$WHEEL_STATE/"
chmod 700 -- "$WHEEL_STATE"
printf '[smoke] run=%s\n[smoke] wheel=%s\n[smoke] log=%s/train.log\n' "$RUN" "$WHEEL_STATE" "$RUN"

exec python scripts/03_rl/train.py \
    --profile smoke16k \
    --pool "$POOL" \
    --model "$SMOKE_MODEL" \
    --output "$RUN" \
    --flywheel \
    --wheel-state "$WHEEL_STATE" \
    --weight-probe \
    "actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION" \
    "trainer.sql_flywheel.embedding_model=$EMBEDDING" \
    "$@"
