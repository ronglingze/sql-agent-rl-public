#!/usr/bin/env bash
# Prepare pinned BIRD and tokenizer assets. Never overwrite a mismatched file.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."

full=0
case "${1:-}" in
  "") ;;
  --full-train) full=1 ;;
  *) echo "usage: $0 [--full-train]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
die() { echo "[ERROR] $*" >&2; exit 1; }
manifest=docs/bird-artifacts.sha256
progress_helper=scripts/00_env/asset_progress.py
read_pin() {
    python -c 'import sys,tomllib; from pathlib import Path; p=tomllib.loads(Path("src/sql_agent_rl/revisions.toml").read_text()); print(p[sys.argv[1]][sys.argv[2]])' "$1" "$2"
}
revision="$(read_pin model base_revision)"
train_revision="$(read_pin bird train_revision)"
scorer_commit="$(read_pin bird scorer_commit)"

# A missing file is recoverable; an existing wrong file is never replaced.
check() {
    local file="$1" key="${2:-$1}" expected actual
    expected="$(awk -v key="$key" '$2 == key {print $1}' "$manifest")"
    [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || die "missing checksum: $key"
    [[ -e "$file" || -L "$file" ]] || return 1
    [[ -f "$file" ]] || die "not a file: $file"
    actual="$(python "$progress_helper" hash "$file")" || die "cannot hash $file"
    [[ "$actual" == "$expected" ]] || die "checksum mismatch: $file (inspect or move it before retrying)"
}
require_file() { check "$@" || die "missing file after preparation: $1"; }
download() {
    local file="$1" url="$2"
    if check "$file"; then echo "[reuse] $file"; return; fi
    mkdir -p "$(dirname -- "$file")"
    echo "[download] $file"
    # Keep a partial download for retry; publish only verified complete bytes.
    curl -fL -C - --retry 5 --connect-timeout 30 -o "$file.part" "$url"
    require_file "$file.part" "$file"
    mv -- "$file.part" "$file"
}
extract() {
    local archive="$1" dest="$2"
    shift 2
    require_file "$archive"
    mkdir -p "$dest"
    python "$progress_helper" extract "$archive" "$dest" "$@"
}

download data/bird/train-filtered.jsonl "https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve/$train_revision/data/train-00000-of-00001.jsonl"
download .vendor/bird_evaluation.py "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/$scorer_commit/bird/llm/src/evaluation.py"

echo "[stage] Dev databases"
dev=data/bird/dev_20240627
dev_missing=0
for file in "$dev/dev.json" "$dev/dev.sql"; do
    check "$file" || dev_missing=1
done
mapfile -t dev_dbs < <(awk '$2 ~ /^data\/bird\/dev_20240627\/dev_databases\/.*\.sqlite$/ {print $2}' "$manifest")
[[ "${#dev_dbs[@]}" == 11 ]] || die "expected 11 pinned Dev databases"
db_missing=0
for file in "${dev_dbs[@]}"; do check "$file" || db_missing=1; done
if (( dev_missing )) || { (( db_missing )) && [[ ! -f "$dev/dev_databases.zip" ]]; }; then
    download data/bird/dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
    extract data/bird/dev.zip data/bird
fi
if (( db_missing )); then extract "$dev/dev_databases.zip" "$dev"; fi
for file in "$dev/dev.json" "$dev/dev.sql" "${dev_dbs[@]}"; do require_file "$file"; done

echo "[stage] Train databases"
train=data/bird/train
sample="$train/train_databases/movie_platform/movie_platform.sqlite"
train_missing=0
check "$sample" || train_missing=1
# Full training needs every DB referenced by the pinned filtered dataset.
missing_train_dbs() {
    python - "$train/train_databases" <<'PY'
import json
import re
import sys
from pathlib import Path
root = Path(sys.argv[1])
with Path("data/bird/train-filtered.jsonl").open() as stream:
    ids = sorted({json.loads(line)["db_id"] for line in stream if line.strip()})
for db in ids:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", db):
        raise ValueError("invalid DB ID")
    if not (root / db / f"{db}.sqlite").is_file():
        print(db)
PY
}
if (( full )); then
    missing="$(missing_train_dbs)"
    [[ -z "$missing" ]] || train_missing=1
fi
if (( train_missing )); then
    if [[ ! -f "$train/train_databases.zip" ]]; then
        download data/bird/train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
        extract data/bird/train.zip data/bird
    fi
    if (( full )); then
        extract "$train/train_databases.zip" "$train"
    else
        extract "$train/train_databases.zip" "$train" 'train_databases/movie_platform/*'
    fi
fi
require_file "$sample"
if (( full )); then
    missing="$(missing_train_dbs)"
    [[ -z "$missing" ]] || die "missing Train databases: $missing"
fi

echo "[stage] Tokenizer"
# Reuse the exact Hugging Face snapshot when already downloaded.
tokenizer="${SQL_AGENT_QWEN_TOKENIZER:-${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Qwen--Qwen3.5-4B/snapshots/$revision}"
tokenizer_files=(tokenizer.json tokenizer_config.json chat_template.jinja)
complete=1
for file in "${tokenizer_files[@]}"; do
    check "$tokenizer/$file" "data/qwen3.5-4b/$file" || complete=0
done
if (( ! complete )); then
    tokenizer=data/qwen3.5-4b
    for file in "${tokenizer_files[@]}"; do
        download "$tokenizer/$file" "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/$revision/$file"
    done
fi
echo "[reuse/ready] tokenizer: $tokenizer"

echo "[stage] DB split"
split=configs/data/cold-start-split.json
[[ -f "$split" ]] || die "missing tracked split manifest: $split (restore from Git)"
echo "[reuse] $split (Base validates its data hash and DB split)"
echo "[ready] BIRD smoke assets, tokenizer and split manifest"
if (( ! full )); then echo "For full training: bash scripts/00_env/prepare_data.sh --full-train"; fi
