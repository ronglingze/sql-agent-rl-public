#!/usr/bin/env python3
"""Rehearse checkpoint-bound dataset cursor policy on real BIRD rows, CPU only."""
import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

from sql_agent_rl.environment.agent import QwenTemplate
from sql_agent_rl.revisions import BASE_REVISION
from sql_agent_rl.rl.flywheel.pool import load_pool
from sql_agent_rl.rl.runtime.resume_handoff import capture_saved_pool, plan_resume, pool_identity, resume_cursor


def ids(batch):
    return [row["task_id"] for row in batch["extra_info"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old-manifest", "new-replay", "tokenizer", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    a = p.parse_args()
    if torch.cuda.is_available():
        p.error("hide GPUs using CUDA_VISIBLE_DEVICES='' before running this CPU rehearsal")
    tasks, _ = load_pool(a.old_manifest)
    report = json.loads((a.new_replay / "summary.json").read_text())
    if report["real_training"] is not False or report["generation"] != "scripted_offline_fixture":
        p.error("expected outputs from the labeled CPU flywheel replay")
    if not report["added"]:
        p.error("expected a verified registry change")
    tokenizer = QwenTemplate.load(a.tokenizer, BASE_REVISION, local_files_only=True).tokenizer
    a.output.mkdir(mode=0o700)
    setup = {"batch_size": 2, "shuffle": False, "num_workers": 0}
    data_config = {"filter_overlong_prompts": False, "return_raw_chat": True}

    def dataset(path):
        return RLHFDataset(str(path), tokenizer, OmegaConf.create({
            **data_config, "cache_dir": str(a.output / "dataset-cache"),
        }))

    old_parquet = a.old_manifest.parent / "tasks.parquet"
    next_parquet = a.new_replay / "next-round.parquet"
    old_ds, next_ds = dataset(old_parquet), dataset(next_parquet)

    def loader(ds):
        return StatefulDataLoader(ds, collate_fn=collate_fn, **setup)

    old = pool_identity(old_parquet, a.old_manifest, version=0, loader_config={**setup, **data_config})
    new = pool_identity(next_parquet, a.new_replay / "backend-state.json",
                        version=report["pool_version"], loader_config={**setup, **data_config})
    progress = loader(old_ds)
    iterator = iter(progress)
    consumed = ids(next(iterator))
    assert consumed == list(tasks)[:2]
    checkpoint = a.output / "global_step_1"
    (checkpoint / "actor").mkdir(parents=True)
    (checkpoint / "actor" / "CPU_CURSOR_FIXTURE").write_text("No model, optimizer or RNG checkpoint.\n")
    torch.save(progress.state_dict(), checkpoint / "data.pt")
    (a.output / "latest_checkpointed_iteration.txt").write_text("1\n")
    recorded = a.output / "saved-pool.json"
    capture_saved_pool(recorded, checkpoint, old)
    A, B = a.output / "same-pool.json", a.output / "next-pool.json"
    plan_resume(A, checkpoint, saved_pool=recorded, target_pool=old, mode="same")
    plan_resume(B, checkpoint, saved_pool=recorded, target_pool=new, mode="next")

    same, changed = loader(old_ds), loader(next_ds)
    assert resume_cursor(A, checkpoint, saved_pool=recorded, target_pool=old,
                         loader=same) == "restored_same_pool_cursor"
    assert ids(next(iter(same))) == ids(next(iterator))
    expected_new = report["next_batch_ids"][0][:2]
    assert resume_cursor(B, checkpoint, saved_pool=recorded, target_pool=new,
                         loader=changed) == "fresh_next_pool_cursor"
    assert ids(next(iter(changed))) == expected_new
    try:
        resume_cursor(A, checkpoint, saved_pool=recorded, target_pool=new, loader=loader(next_ds))
    except ValueError as err:
        assert "fingerprint mismatch" in str(err)
    else:
        raise AssertionError("same-pool plan accepted new data")
    summary = {
        "cpu_cursor_contract_only": True, "model_optimizer_restored": False, "checkpoint_step": 1,
        "old_rows": len(old_ds), "new_rows": len(next_ds), "old_consumed_ids": consumed,
        "same_pool_continues_at": list(tasks)[2:4], "new_pool_starts_at": expected_new,
        "rejected_wrong_plan": True, "gpu_runs": 0,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
