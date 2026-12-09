import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch


GROUP_CODE = Path(__file__).resolve().parents[3] / "expressivity-theory"
sys.path.insert(0, str(GROUP_CODE))

import groups  # noqa: E402


def _argv(run_dir, tag, stop_after=None, resume=None):
    argv = [
        "--group", "Z2",
        "--L", "1",
        "--d", "8",
        "--H", "2",
        "--dmlp", "16",
        "--T", "4",
        "--Ttest", "6",
        "--steps", "6",
        "--B", "4",
        "--lr", "0.01",
        "--wd", "0",
        "--seed", "7",
        "--pos", "rope",
        "--tag", tag,
        "--curric", "0",
        "--warmup-steps", "2",
        "--checkpoint-every", "2",
        "--log-every", "1",
        "--eval-batches", "1",
        "--eval-batch-size", "8",
        "--run-dir", str(run_dir),
    ]
    if stop_after is not None:
        argv.extend(["--stop-after", str(stop_after)])
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    return argv


def _args(run_dir, tag, stop_after=None, resume=None):
    return groups.parse_args(_argv(run_dir, tag, stop_after, resume))


def _assert_nested_equal(left, right):
    assert type(left) is type(right)
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def test_checkpoint_roundtrip_and_exact_resume(tmp_path):
    partial = groups.train(_args(tmp_path, "_resumed", stop_after=3))
    assert partial["status"] == "stopped"
    checkpoint_path = Path(partial["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["next_step"] == 3
    assert {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "train_rng_state",
        "torch_rng_state",
        "Tcur",
        "config",
        "git",
    }.issubset(checkpoint)

    subprocess.run(
        [
            sys.executable,
            str(GROUP_CODE / "groups.py"),
            *_argv(tmp_path, "_resumed", resume=checkpoint_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    resumed = json.loads((tmp_path / "Z2_L1_d8_T4_s7_resumed.json").read_text())
    uninterrupted = groups.train(_args(tmp_path, "_uninterrupted"))
    assert resumed["status"] == uninterrupted["status"] == "completed"
    assert resumed["pos_acc"] == uninterrupted["pos_acc"]

    resumed_checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    uninterrupted_checkpoint = torch.load(
        tmp_path / "Z2_L1_d8_T4_s7_uninterrupted.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert resumed_checkpoint["next_step"] == uninterrupted_checkpoint["next_step"] == 6
    _assert_nested_equal(
        resumed_checkpoint["model_state"], uninterrupted_checkpoint["model_state"]
    )
    _assert_nested_equal(
        resumed_checkpoint["optimizer_state"],
        uninterrupted_checkpoint["optimizer_state"],
    )
    _assert_nested_equal(
        resumed_checkpoint["train_rng_state"],
        uninterrupted_checkpoint["train_rng_state"],
    )

    with pytest.raises(FileExistsError):
        groups.train(_args(tmp_path, "_uninterrupted"))
