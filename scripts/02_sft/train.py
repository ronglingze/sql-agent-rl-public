"""Single-GPU SFT v2 with native Swift packing."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

from sql_agent_rl.config import load_config
from sql_agent_rl.revisions import BASE_REVISION

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "datasets/sft-v2"


def train(args, opts):
    import torch
    from swift.pipelines import sft_main

    if torch.cuda.device_count() != 1 or int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Expose exactly one GPU to a single process")
    # Qwen3.5 uses variable-length kernels for both full and linear attention.
    from flash_attn import flash_attn_varlen_func
    from fla.modules.convolution import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if not all(map(callable, (flash_attn_varlen_func, causal_conv1d, chunk_gated_delta_rule))):
        raise RuntimeError("Missing variable-length attention kernels")

    options = dict(opts, model=str(args.model_dir), dataset=str(args.data),
                   val_dataset=str(args.val_dataset), output_dir=str(args.output), add_version=False)
    argv = []
    for key, value in options.items():
        argv.extend(["--" + key, str(value).lower() if isinstance(value, bool) else str(value)])
    sft_main(argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=V2 / "sft_candidates.jsonl")
    parser.add_argument("--val-dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviewed", required=True, action="store_true", help="Confirm v2 human review")
    args = parser.parse_args()
    opts = load_config(ROOT / "configs/sft/default.toml")["swift"]
    if opts["packing"] and opts["group_by_length"]:
        parser.error("Disable group_by_length when using packing")
    if version("ms-swift") != "4.6.2" or version("transformers") != "5.9.0":
        parser.error("Expected ms-swift 4.6.2 and Transformers 5.9.0")
    manifest = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    if not args.model_dir.is_dir() or args.model_dir.name != BASE_REVISION or args.output.exists():
        parser.error("Require pinned local model snapshot and a new output directory")
    with args.data.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["dataset_sha256"]:
            parser.error("Expected uncompressed SFT v2 JSONL")
    if not args.val_dataset.is_file() or args.val_dataset.samefile(args.data):
        parser.error("Provide separate validation trajectories from held-out databases")
    with args.val_dataset.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() == manifest["dataset_sha256"]:
            parser.error("Validation cannot be a copy of the training set")
    train(args, opts)


if __name__ == "__main__":
    main()
