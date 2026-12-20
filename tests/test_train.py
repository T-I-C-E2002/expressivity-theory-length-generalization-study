import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gwp import train as gtrain
from gwp.evaluate import evaluate

SRC = Path(__file__).resolve().parents[1] / "src"
NAME = "Z2_L1_d8_m16_T4_rope_c0_s7"


def _argv(run_dir, tag, stop_after=None, resume=None, extra=()):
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
        *extra,
    ]
    if stop_after is not None:
        argv.extend(["--stop-after", str(stop_after)])
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    return argv


def _args(run_dir, tag, stop_after=None, resume=None, extra=()):
    return gtrain.parse_args(_argv(run_dir, tag, stop_after, resume, extra))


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


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _resume_in_fresh_process(run_dir, tag, checkpoint_path, extra=()):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    subprocess.run(
        [
            sys.executable, "-m", "gwp.train",
            *_argv(run_dir, tag, resume=checkpoint_path, extra=extra),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize("extra", [(), ("--eval-every", "1", "--track-size", "16")])
def test_checkpoint_roundtrip_and_exact_resume(tmp_path, extra):
    partial = gtrain.train(_args(tmp_path, "_resumed", stop_after=3, extra=extra))
    assert partial["status"] == "stopped"
    checkpoint_path = Path(partial["checkpoint"])
    checkpoint = _load(checkpoint_path)
    assert checkpoint["schema_version"] == 2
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
        "environment",
        "eval_log",
        "plateau",
    }.issubset(checkpoint)

    _resume_in_fresh_process(tmp_path, "_resumed", checkpoint_path, extra)
    resumed = json.loads((tmp_path / f"{NAME}_resumed.json").read_text())
    uninterrupted = gtrain.train(_args(tmp_path, "_uninterrupted", extra=extra))
    assert resumed["status"] == uninterrupted["status"] == "completed"
    assert resumed["pos_acc"] == uninterrupted["pos_acc"]
    assert resumed["eval_log"] == uninterrupted["eval_log"]

    resumed_checkpoint = _load(checkpoint_path)
    uninterrupted_checkpoint = _load(tmp_path / f"{NAME}_uninterrupted.pt")
    assert resumed_checkpoint["next_step"] == uninterrupted_checkpoint["next_step"] == 6
    for key in ("model_state", "optimizer_state", "train_rng_state", "plateau"):
        _assert_nested_equal(resumed_checkpoint[key], uninterrupted_checkpoint[key])

    with pytest.raises(FileExistsError):
        gtrain.train(_args(tmp_path, "_uninterrupted", extra=extra))


def test_tracking_does_not_change_the_training_trajectory(tmp_path):
    plain = gtrain.train(_args(tmp_path, "_plain"))
    tracked = gtrain.train(
        _args(tmp_path, "_tracked", extra=("--eval-every", "2", "--track-size", "16"))
    )
    assert plain["log"] == tracked["log"]
    _assert_nested_equal(
        _load(tmp_path / f"{NAME}_plain.pt")["model_state"],
        _load(tmp_path / f"{NAME}_tracked.pt")["model_state"],
    )
    assert [entry["step"] for entry in tracked["eval_log"]] == [2, 4, 6]
    assert tracked["trained_pos_acc"] == tracked["eval_log"][-1]["pos_acc"]


def test_plateau_rule_stops_and_completes(tmp_path):
    # An unreachable min-delta means no step counts as an improvement.
    result = gtrain.train(
        _args(
            tmp_path,
            "_plateau",
            extra=("--eval-every", "1", "--track-size", "16",
                   "--patience", "2", "--min-delta", "2"),
        )
    )
    assert result["status"] == "completed"
    assert result["stop_reason"] == "plateau"
    assert result["steps_completed"] == 2
    checkpoint = _load(tmp_path / f"{NAME}_plateau.pt")
    assert checkpoint["next_step"] == 2
    assert checkpoint["stop_reason"] == "plateau"


def test_budget_stop_is_recorded(tmp_path):
    result = gtrain.train(_args(tmp_path, "_budget"))
    assert result["stop_reason"] == "budget"
    assert result["steps_completed"] == 6


def test_patience_requires_tracking(tmp_path):
    with pytest.raises(ValueError, match="--patience needs"):
        gtrain.train(_args(tmp_path, "_bad", extra=("--patience", "5")))


def test_constant_schedule_holds_after_warmup():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    schedule = gtrain.WarmupSchedule(optimizer, 0.5, 2, 10, kind="constant")
    assert [schedule.set_step(step) for step in range(5)] == [0.0, 0.25, 0.5, 0.5, 0.5]
    cosine = gtrain.WarmupSchedule(optimizer, 0.5, 0, 10, kind="cosine")
    assert cosine.set_step(9) == pytest.approx(0.0)


def test_evaluate_reads_a_schema_two_checkpoint(tmp_path):
    gtrain.train(_args(tmp_path, "_eval"))
    result = evaluate(tmp_path / f"{NAME}_eval.pt", lengths=[1, 2, 3], batch_size=3)
    assert result["lengths"]["3"]["sequences"] == 8
    assert len(result["lengths"]["3"]["position_accuracy"]) == 3


def _device_run(run_dir, device, tag):
    return gtrain.train(_args(run_dir, tag, extra=("--device", device)))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_run_matches_cpu_closely(tmp_path):
    cpu = _device_run(tmp_path, "cpu", "_cpu")
    mps = _device_run(tmp_path, "mps", "_mps")
    np.testing.assert_allclose(
        [entry["loss"] for entry in mps["log"]],
        [entry["loss"] for entry in cpu["log"]],
        rtol=1e-4,
    )
    assert mps["environment"]["device"] == "mps"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_resume_is_exact(tmp_path):
    extra = ("--device", "cuda", "--eval-every", "1", "--track-size", "16")
    partial = gtrain.train(_args(tmp_path, "_cuda_resumed", stop_after=3, extra=extra))
    _resume_in_fresh_process(tmp_path, "_cuda_resumed", partial["checkpoint"], extra)
    uninterrupted = gtrain.train(_args(tmp_path, "_cuda_uninterrupted", extra=extra))
    resumed = json.loads((tmp_path / f"{NAME}_cuda_resumed.json").read_text())
    assert resumed["eval_log"] == uninterrupted["eval_log"]
    _assert_nested_equal(
        _load(partial["checkpoint"])["model_state"],
        _load(tmp_path / f"{NAME}_cuda_uninterrupted.pt")["model_state"],
    )
    assert uninterrupted["environment"]["allow_tf32"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_run_matches_cpu_closely(tmp_path):
    cpu = _device_run(tmp_path, "cpu", "_cpu")
    cuda = _device_run(tmp_path, "cuda", "_gpu")
    np.testing.assert_allclose(
        [entry["loss"] for entry in cuda["log"]],
        [entry["loss"] for entry in cpu["log"]],
        rtol=1e-4,
    )
