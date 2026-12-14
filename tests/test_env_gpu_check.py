from pathlib import Path
import runpy

import pytest


gpu_layout = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "00_env" / "check_gpu.py")
)["gpu_layout"]


def test_gpu_check_selects_one_explicit_gpu():
    assert gpu_layout(1, 1, {"CUDA_VISIBLE_DEVICES": "GPU-selected"}) == (
        0, 1, ("GPU-selected",)
    )


def test_gpu_check_assigns_two_devices_by_local_rank():
    env = {"CUDA_VISIBLE_DEVICES": "1,0", "RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"}
    assert gpu_layout(2, 2, env) == (1, 2, ("1", "0"))


@pytest.mark.parametrize("devices,count,env", [
    (1, 1, {}),
    (1, 1, {"CUDA_VISIBLE_DEVICES": "-1"}),
    (1, 2, {"CUDA_VISIBLE_DEVICES": "0"}),
    (1, 1, {"CUDA_VISIBLE_DEVICES": "0", "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}),
    (2, 2, {"CUDA_VISIBLE_DEVICES": "1,1"}),
    (2, 2, {"CUDA_VISIBLE_DEVICES": "1,0"}),
    (2, 2, {"CUDA_VISIBLE_DEVICES": "1,0", "RANK": "0", "LOCAL_RANK": "1", "WORLD_SIZE": "2"}),
])
def test_gpu_check_rejects_unexpected_layout(devices, count, env):
    with pytest.raises(ValueError):
        gpu_layout(devices, count, env)
