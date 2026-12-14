#!/usr/bin/env python3
"""Check CUDA BF16 autograd and, with torchrun, a two-GPU NCCL collective."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import timedelta
import json
import os
from time import perf_counter


def gpu_layout(
    devices: int, visible_count: int, environ: Mapping[str, str]
) -> tuple[int, int, tuple[str, ...]]:
    labels = tuple(item.strip() for item in environ.get("CUDA_VISIBLE_DEVICES", "").split(","))
    if len(labels) != devices or len(set(labels)) != devices or any(
        not (item.isdecimal() or item.startswith(("GPU-", "MIG-"))) for item in labels
    ):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly the selected GPU indices or UUIDs.")
    if visible_count != devices:
        raise ValueError(f"Expected {devices} visible CUDA device(s), found {visible_count}.")
    launch = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    if devices == 1 and not any(key in environ for key in launch):
        return 0, 1, labels
    try:
        rank, local_rank, world_size = (int(environ[key]) for key in launch)
    except (ValueError, KeyError) as exc:
        raise ValueError("For two GPUs, use local torchrun with --nproc-per-node=2.") from exc
    if devices != 2 or world_size != 2 or rank != local_rank or not 0 <= local_rank < 2:
        raise ValueError("Expected two local torchrun ranks, one on each visible GPU.")
    return local_rank, world_size, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()

    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        parser.exit(1, f"PyTorch is not installed or cannot be imported: {exc}\n")
    try:
        rank, world_size, labels = gpu_layout(args.devices, torch.cuda.device_count(), os.environ)
    except ValueError as exc:
        parser.error(str(exc))

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error(f"{str(device)} does not support native BF16.")
    if world_size == 2:
        dist.init_process_group("nccl", timeout=timedelta(seconds=60), device_id=device)
    try:
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        x = torch.full((256, 256), 0.0625, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.full_like(x, 0.0625, requires_grad=True)
        loss = (x @ w).float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        if not torch.isfinite(loss).item() or any(
            grad is None or not torch.isfinite(grad).all().item() or not torch.count_nonzero(grad).item()
            for grad in (x.grad, w.grad)
        ):
            raise RuntimeError("CUDA BF16 check produced a non-finite loss or an invalid gradient.")
        nccl_version = None
        nccl_sum = None
        if world_size == 2:
            value = torch.tensor(float(rank + 1), device=device)
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
            nccl_sum = value.item()
            if nccl_sum != 3.0:
                raise RuntimeError(f"NCCL all-reduce yielded {nccl_sum}, expected 3.0.")
            nccl_version = torch.cuda.nccl.version()

        mib = 1024**2
        print(json.dumps({
            "rank": rank,
            "world_size": world_size,
            "device_selector": str(rank),
            "device": str(device),
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "nccl": nccl_version,
            "nccl_sum": nccl_sum,
            "loss": loss.item(),
            "forward_backward_seconds": elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib,
        }), flush=True)
    finally:
        if world_size == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
