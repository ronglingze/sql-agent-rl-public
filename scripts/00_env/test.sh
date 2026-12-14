#!/usr/bin/env bash
# Run the resource-backed suite without manually exporting paths.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root="$PWD"
revision="$(python -c 'from sql_agent_rl.revisions import BASE_REVISION; print(BASE_REVISION)')"
cached="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Qwen--Qwen3.5-4B/snapshots/$revision"
tokenizer="$root/data/qwen3.5-4b"
if [[ -f "$cached/tokenizer.json" && -f "$cached/tokenizer_config.json" && -f "$cached/chat_template.jinja" ]]; then
    tokenizer="$cached"
fi
export SQL_AGENT_QWEN_TOKENIZER="${SQL_AGENT_QWEN_TOKENIZER:-$tokenizer}"
export SQL_AGENT_BIRD_DEV="${SQL_AGENT_BIRD_DEV:-$root/data/bird/dev_20240627}"
export SQL_AGENT_BIRD_TRAIN="${SQL_AGENT_BIRD_TRAIN:-$root/data/bird}"
export SQL_AGENT_BIRD_SCORER="${SQL_AGENT_BIRD_SCORER:-$root/.vendor/bird_evaluation.py}"
for file in "$SQL_AGENT_QWEN_TOKENIZER/tokenizer.json" "$SQL_AGENT_QWEN_TOKENIZER/tokenizer_config.json" \
    "$SQL_AGENT_QWEN_TOKENIZER/chat_template.jinja" "$SQL_AGENT_BIRD_DEV/dev.json" \
    "$SQL_AGENT_BIRD_TRAIN/train-filtered.jsonl" "$SQL_AGENT_BIRD_SCORER" \
    "$SQL_AGENT_BIRD_TRAIN/train/train_databases/movie_platform/movie_platform.sqlite"; do
    [[ -f "$file" ]] || { echo "[ERROR] Missing $file; run bash scripts/00_env/prepare_data.sh" >&2; exit 1; }
done
# Fail early instead of silently skipping the RL retrieval test.
python -c 'import faiss; from importlib.metadata import version; assert version("faiss-cpu") == "1.13.2", "FAISS version differs"; print("[OK] FAISS", version("faiss-cpu"))' \
    || { echo "In sql-rl, run: python -m pip install --no-deps --only-binary=:all: -r requirements/rl-overrides.txt" >&2; exit 1; }
if [[ $# == 0 ]]; then set -- -q; fi
exec python -m pytest "$@"
