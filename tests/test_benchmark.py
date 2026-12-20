import json

import numpy as np
import pytest

from gwp import benchmark


def test_time_model_recovers_known_coefficients():
    truth = np.array([0.002, 0.001, 0.00001])
    points = {(L, T): truth @ np.array([1.0, L, L * T])
              for L, T in [(1, 8), (2, 16), (4, 32), (6, 64)]}
    np.testing.assert_allclose(benchmark.fit_seconds_per_step(points), truth, atol=1e-12)


def test_estimate_prices_each_run_by_its_shape():
    spec = {"name": "e", "base": {"steps": 1000, "T": 8},
            "grids": [{"grid": {"L": [1, 2]}}]}
    coefficients = np.array([0.0, 0.01, 0.0])  # 10 ms per layer per step
    result = benchmark.estimate(spec, coefficients, speedup=2.0, expected_steps=500)
    # (1 + 2 layers) x 10 ms x 1000 steps = 30 s, halved by the speedup.
    assert result["gpu_hours_at_full_budget"] == pytest.approx(15 / 3600)
    assert result["gpu_hours_at_expected_steps"] == pytest.approx(7.5 / 3600)


def test_benchmark_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    sweep_file = tmp_path / "s.yaml"
    sweep_file.write_text(
        "name: s\nbase: {steps: 100}\ngrids:\n  - grid: {L: [1, 2], T: [4]}\n"
    )
    output = tmp_path / "bench.json"
    report = benchmark.main([
        "--device", "cpu", "--group", "Z2", "--d", "8", "--dmlp", "16", "--B", "4",
        "--steps", "30", "--shapes", "1:4,2:4,1:8", "--procs", "1,2", "--per-gpu", "2",
        "--sweep", str(sweep_file), "--output", str(output),
    ])
    saved = json.loads(output.read_text())
    assert set(saved["seconds_per_step"]) == {"1:4", "2:4", "1:8"}
    assert saved["concurrency"]["by_processes"]["1"]["speedup_vs_one"] == pytest.approx(1.0)
    assert saved["estimate"]["runs"] == 2
    assert report["estimate"]["gpu_hours_at_full_budget"] > 0


def test_steady_rate_skips_the_first_step():
    result = {"timing": [[0, 5.0], [10, 5.5], [20, 6.0]]}
    assert benchmark.steady_seconds_per_step(result) == pytest.approx(0.05)
