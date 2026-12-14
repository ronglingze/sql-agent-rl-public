#!/usr/bin/env python3
"""Check trusted local veRL FSDP2 LoRA snapshots without initializing CUDA."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor


def load(path):
    # Native veRL stores DTensor and scheduler/RNG objects in local checkpoints.
    return torch.load(path, map_location="cpu", weights_only=False)


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def inspect(checkpoint, previous=None):
    folder = checkpoint / "actor"
    model_files = sorted(folder.glob("model_world_size_*_rank_*.pt"))
    if not model_files:
        raise ValueError("missing native actor shards")
    ranks = []
    for path in model_files:
        suffix = path.name.removeprefix("model_")
        model = load(path)
        optimizer = load(folder / f"optim_{suffix}")
        scheduler = load(folder / f"extra_state_{suffix}")["lr_scheduler"]["last_epoch"]
        lora_b = {key: local(value) for key, value in model.items() if ".lora_B." in key}
        before = load(previous / "actor" / path.name) if previous else None
        changed = sum(not torch.equal(value, local(before[key])) if before else bool(value.count_nonzero())
                      for key, value in lora_b.items())
        finite = all(bool(local(value).isfinite().all()) for value in model.values())
        steps, nonzero_moments = Counter(), 0
        for state in optimizer["state"].values():
            if state:
                steps[int(local(state["step"]).item())] += 1
                moments = [local(state[name]) for name in ("exp_avg", "exp_avg_sq")]
                finite &= all(bool(moment.isfinite().all()) for moment in moments)
                nonzero_moments += any(bool(moment.count_nonzero()) for moment in moments)
        if not finite or not steps or not lora_b:
            raise ValueError("nonfinite state or incomplete LoRA checkpoint")
        ranks.append(dict(shard=suffix, lora_b=len(lora_b), changed_lora_b=changed, adam_steps=dict(steps),
                          nonzero_adam_moments=nonzero_moments, scheduler_last_epoch=scheduler, finite=finite))
    return ranks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.checkpoint, args.previous), indent=2))
