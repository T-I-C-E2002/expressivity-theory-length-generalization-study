import json
from pathlib import Path

import pytest
import yaml

from gwp import sweep
from gwp import train as gtrain

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

TINY = {
    "name": "tiny",
    "base": {
        "group": "Z2", "L": 1, "d": 8, "H": 2, "dmlp": 16, "T": 4, "Ttest": 6,
        "steps": 6, "B": 4, "lr": 0.01, "wd": 0, "curric": 0, "warmup_steps": 2,
        "checkpoint_every": 2, "log_every": 1, "eval_batches": 1, "eval_batch_size": 8,
    },
    "grids": [{"grid": {"seed": [0, 1, 2]}}],
}


def test_expand_names_dedupes_and_rejects_collisions():
    spec = {
        "name": "x",
        "base": {"group": "A5", "T": 8},
        "grids": [
            {"grid": {"L": [1, 2], "seed": [0, 1]}},
            {"grid": {"L": [2], "seed": [0]}},           # identical to a run above
            {"grid": {"lr": [0.001, 0.002], "seed": [0]}},  # lr is not in the name
        ],
    }
    runs = sweep.expand(spec)
    assert len(runs) == 4 + 2
    assert "A5_L2_d64_m512_T8_rope_c1_s0" in runs
    assert "A5_L2_d64_m512_T8_rope_c1_s0_lr0.001" in runs

    clash = {"name": "x", "grids": [{"grid": {"seed": [0]}},
                                    {"base": {"lr": 0.5}, "grid": {"seed": [0]}}]}
    with pytest.raises(ValueError, match="add a `tag`"):
        sweep.expand(clash)
    with pytest.raises(ValueError, match="set by the launcher"):
        sweep.expand({"name": "x", "grids": [{"base": {"device": "cuda"}, "grid": {}}]})
    with pytest.raises(ValueError, match="in both base and grid"):
        sweep.expand({"name": "x", "grids": [{"base": {"L": 1}, "grid": {"L": [2]}}]})


def test_argv_round_trips_through_the_training_parser():
    run_args = {"group": "S3", "L": 3, "Ttest": 32, "eval_every": 100,
                "min_delta": 0.01, "Tcur0": 4, "overwrite": True}
    namespace = gtrain.parse_args(sweep.to_argv(run_args))
    assert (namespace.group, namespace.L, namespace.Ttest) == ("S3", 3, 32)
    assert (namespace.eval_every, namespace.min_delta, namespace.Tcur0) == (100, 0.01, 4)
    assert namespace.overwrite is True


def test_phase1_grid_has_the_planned_size():
    runs = sweep.expand(yaml.safe_load((CONFIGS / "phase1.yaml").read_text()))
    # Main and curriculum grids over S3, A5, S5 (Z2 dropped before launch), width, positional
    # encoding, head-count runs (H = 1, 2, 8).
    assert len(runs) == 720 + 720 + (320 - 40) + 80 + 30
    assert not any(name.startswith("Z2_") for name in runs)
    assert sum(1 for name in runs if "_learned_" in name) == 40
    smoke = sweep.expand(yaml.safe_load((CONFIGS / "phase0_smoke.yaml").read_text()))
    assert len(smoke) == 20


def _launch(tmp_path, spec, workers=2):
    runs = sweep.expand(spec)
    run_dir = tmp_path / "sweeps" / spec["name"] / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = tmp_path / "registry.jsonl"
    counts = sweep.launch(
        spec, runs, run_dir, registry, [({}, "cpu", "cpu")] * workers, poll=0.05
    )
    return runs, run_dir, registry, counts


def test_launch_registers_skips_resumes_and_detects_tampering(tmp_path):
    runs, run_dir, registry, counts = _launch(tmp_path, TINY)
    assert counts == {"completed": 3}
    assert sweep.verify(TINY, runs, run_dir, registry) == []

    # A second launch finds nothing to do.
    assert _launch(tmp_path, TINY)[3] == {}

    # A run with a checkpoint but no result is resumed, not restarted.
    name = "Z2_L1_d8_m16_T4_rope_c0_s0"
    before = json.loads((run_dir / f"{name}.json").read_text())
    gtrain.train(gtrain.parse_args(sweep.to_argv(runs[name]) + [
        "--name", name, "--run-dir", str(run_dir), "--overwrite", "--stop-after", "3"]))
    (run_dir / f"{name}.json").unlink()
    assert sweep.run_state(run_dir, name) == "resume"
    assert _launch(tmp_path, TINY)[3] == {"completed": 1}
    after = json.loads((run_dir / f"{name}.json").read_text())
    assert after["pos_acc"] == before["pos_acc"]
    assert sweep.verify(TINY, runs, run_dir, registry) == []

    # Changing a finished artifact is caught.
    result = run_dir / f"{name}.json"
    result.write_text(result.read_text().replace('"status": "completed"',
                                                 '"status": "completed", "x": 1'))
    problems = sweep.verify(TINY, runs, run_dir, registry)
    assert problems == [f"{name}: result differs from its registered hash"]


def test_failed_runs_are_registered_as_failed(tmp_path):
    spec = {**TINY, "name": "broken",
            "grids": [{"base": {"Tcur0": 9}, "grid": {"seed": [0]}}]}  # Tcur0 > T
    _, _, registry, counts = _launch(tmp_path, spec, workers=1)
    assert counts == {"failed": 1}
    entry = json.loads(registry.read_text().splitlines()[-1])
    assert entry["status"] == "failed" and entry["returncode"] != 0


def test_filter_selects_runs_by_name():
    runs = sweep.expand(yaml.safe_load((CONFIGS / "phase1.yaml").read_text()))
    subset = sweep.select(runs, r"^A5_L[23]_d64_m512_T(8|16|32)_rope_c0_s[0-4]$")
    assert len(subset) == 2 * 3 * 5
    assert sweep.select(runs, "") is runs


def test_sigterm_stops_runs_as_interrupted_and_they_resume(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    spec = {**TINY, "name": "slow",
            "base": {**TINY["base"], "steps": 100000, "checkpoint_every": 50}}
    sweep_file = tmp_path / "slow.yaml"
    sweep_file.write_text(yaml.safe_dump(spec))
    run_dir = tmp_path / "sweeps" / "slow" / "runs"
    env = dict(os.environ, PYTHONPATH=str(sweep.SRC))
    process = subprocess.Popen(
        [sys.executable, "-m", "gwp.sweep", str(sweep_file), "--cpu-workers", "3",
         "--root", str(tmp_path)],
        env=env, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 60
    while len(list(run_dir.glob("*.pt"))) < 3 and time.time() < deadline:
        time.sleep(0.2)
    os.killpg(process.pid, signal.SIGTERM)
    output, _ = process.communicate(timeout=60)
    assert process.returncode == 130, output
    entries = [json.loads(line) for line in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert len(entries) == 3 and {entry["status"] for entry in entries} == {"interrupted"}
    runs = sweep.expand(spec)
    assert {sweep.run_state(run_dir, name) for name in runs} == {"resume"}
