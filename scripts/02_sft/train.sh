#!/usr/bin/env bash
# Single GPU. Run from any directory. Each invocation creates a fresh output directory.
# Fresh training. Save the latest adapter only, without optimizer state.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
ROOT=$PWD
if [[ -n "${SFT_ENV:-}" ]]; then export PATH="$SFT_ENV/bin:$PATH"; fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NPROC_PER_NODE=1 MASTER_PORT="${MASTER_PORT:-29671}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True
DATA="$ROOT/datasets/sft-v2/sft_candidates.jsonl"
REV=$(python -c 'from sql_agent_rl.revisions import BASE_REVISION; print(BASE_REVISION)')
MODEL="${SFT_MODEL_ROOT:-${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Qwen--Qwen3.5-4B/snapshots}/$REV"
test -f "$MODEL/config.json"
OUT="$ROOT/runs/sft-v2-default-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT/runs"
mkdir "$OUT"
echo "$OUT"
exec >>"$OUT/train.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
cp scripts/02_sft/train.sh "$OUT/launch.sh"
cp datasets/sft-v2/manifest.json "$OUT/"
python - "$DATA" "$REV" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
meta=json.loads(p.with_name('manifest.json').read_text())
assert meta['model_revision']==sys.argv[2]
assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['dataset_sha256']
with p.open() as f:
    assert sum(1 for line in f)==meta['selected_rows']==6777
from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
assert is_fast_path_available
print('v2', meta['selected_rows'], 'reviewed', meta['reviewed'], 'fast path', is_fast_path_available)
PY
export SFT_GC_THRESHOLD=6144
PLUGIN="$ROOT/src/sql_agent_rl/sft/length_checkpointing.py"
cp "$PLUGIN" "$OUT/"
echo "SFT_GC_THRESHOLD=$SFT_GC_THRESHOLD"
VAL=(--eval_strategy no)
if [[ -n "${SFT_VAL_DATASET:-}" ]]; then
    test -s "$SFT_VAL_DATASET"
    VAL=(--val_dataset "$SFT_VAL_DATASET" --eval_strategy steps --eval_steps 50)
fi
swift sft --model "$MODEL" --model_type qwen3_5 --template qwen3_5 \
  --dataset "$DATA" --split_dataset_ratio 0 "${VAL[@]}" \
  --output_dir "$OUT" --add_version false --report_to none \
  --tuner_type lora --torch_dtype bfloat16 --bf16 true --attn_impl sdpa \
  --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
  --preserve_thinking true --loss_scale default+ignore_empty_think \
  --max_length 16384 --packing false --group_by_length true --lazy_tokenize false --strict true \
  --use_logits_to_keep true --gradient_checkpointing true --external_plugins "$PLUGIN" --callbacks length_checkpointing --deepspeed zero2 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 --num_train_epochs 1 --warmup_ratio 0.05 \
  --dataset_num_proc 4 --dataloader_num_workers 4 --seed 42 --data_seed 42 \
  --save_strategy steps --save_steps 50 --save_total_limit 1 --save_only_model true --logging_steps 5 --logging_first_step true
