"""Time training on one device and estimate the GPU-hours a sweep needs.

    python -m gwp.benchmark --device cuda --gpu 0 --sweep configs/phase1.yaml

Two measurements, both with real gwp.train subprocesses at fixed length (no curriculum,
no tracking):

1. Seconds per step for one process at each --shapes L:T (A5, d 64, dmlp 512 by default).
2. Throughput with k processes sharing the device, at the heaviest shape, for each --procs k.

Rates are steady-state: measured between log points after the first step, so process
start-up and one-off kernel compilation are excluded.

The estimate fits seconds/step = c0 + c1*L + c2*L*T to (1), sums steps x seconds/step over the
sweep's runs, and divides by the measured speedup at --per-gpu processes. Steps per run are
unknown before training (the plateau rule), so the estimate is reported both at each run's
full budget and at --expected-steps. Width (d, dmlp) is not modeled; such runs are priced as
d 64 / dmlp 512.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from gwp import sweep
from gwp import train as gtrain

SRC = Path(__file__).resolve().parents[1]


def _bench_argv(args, L, T, run_dir, tag):
    return [
        sys.executable, "-m", "gwp.train",
        "--group", args.group, "--L", str(L), "--T", str(T), "--Ttest", str(T),
        "--d", str(args.d), "--dmlp", str(args.dmlp), "--H", "4", "--B", str(args.B),
        "--steps", str(args.steps), "--curric", "0", "--eval-every", "0",
        "--checkpoint-every", str(args.steps), "--log-every", str(max(1, args.steps // 10)),
        "--eval-batches", "1", "--eval-batch-size", "64",
        "--device", args.device, "--tag", tag, "--run-dir", str(run_dir), "--overwrite",
    ]


def _run_batch(args, L, T, k, run_dir):
    """Start k identical runs at once; return per-process results and wall seconds."""
    env = dict(os.environ, PYTHONPATH=str(SRC))
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    started = time.time()
    processes = []
    for i in range(k):
        tag = f"_bench_k{k}_{i}"
        processes.append((tag, subprocess.Popen(
            _bench_argv(args, L, T, run_dir, tag),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, text=True,
        )))
    results = []
    for tag, process in processes:
        _, stderr = process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"benchmark run failed:\n{stderr}")
        name = f"{args.group}_L{L}_d{args.d}_m{args.dmlp}_T{T}_rope_c0_s0{tag}"
        results.append(json.loads((run_dir / f"{name}.json").read_text()))
    return results, time.time() - started


def steady_seconds_per_step(result):
    """Seconds per step between the second and last log points.

    The first step pays one-off costs (kernel compilation, library start-up), so it is
    excluded."""
    timing = result["timing"]
    if len(timing) < 3:
        raise ValueError("need at least three timing points; raise --steps")
    (first_step, first_time), (last_step, last_time) = timing[1], timing[-1]
    return (last_time - first_time) / (last_step - first_step)


def fit_seconds_per_step(points):
    """Least-squares fit of seconds/step = c0 + c1*L + c2*L*T to {(L, T): seconds/step}."""
    features = np.array([[1.0, L, L * T] for (L, T) in points])
    target = np.array(list(points.values()))
    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    return coefficients


def predict(coefficients, L, T):
    return float(max(coefficients @ np.array([1.0, L, L * T]), 1e-6))


def estimate(spec, coefficients, speedup, expected_steps):
    runs = sweep.expand(spec)
    budget = expected = 0.0
    for run_args in runs.values():
        namespace = gtrain.parse_args(sweep.to_argv(run_args))
        seconds = predict(coefficients, namespace.L, namespace.T)
        budget += namespace.steps * seconds
        expected += min(namespace.steps, expected_steps) * seconds
    return {
        "runs": len(runs),
        "gpu_hours_at_full_budget": budget / speedup / 3600,
        "gpu_hours_at_expected_steps": expected / speedup / 3600,
        "expected_steps": expected_steps,
        "speedup_used": speedup,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the runs")
    ap.add_argument("--group", default="A5")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--dmlp", type=int, default=512)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--shapes", default="1:8,2:16,2:64,4:32,6:16,6:64",
                    help="comma-separated L:T pairs timed with one process")
    ap.add_argument("--procs", default="1,2,4,8,12,16",
                    help="process counts sharing the device, at the heaviest shape")
    ap.add_argument("--per-gpu", type=int, default=8,
                    help="processes per GPU the estimate assumes (must be in --procs)")
    ap.add_argument("--sweep", type=Path, help="sweep file to estimate")
    ap.add_argument("--expected-steps", type=int, default=60000)
    ap.add_argument("--output", type=Path,
                    default=gtrain.REPO_ROOT / "artifacts" / "benchmarks"
                    / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json")
    args = ap.parse_args(argv)
    shapes = [tuple(int(v) for v in item.split(":")) for item in args.shapes.split(",")]
    procs = [int(k) for k in args.procs.split(",")]
    if args.per_gpu not in procs:
        raise ValueError("--per-gpu must be one of --procs")
    if len(shapes) < 3:
        raise ValueError("need at least three shapes to fit the time model")

    report = {"settings": vars(args) | {"output": str(args.output),
                                        "sweep": str(args.sweep) if args.sweep else None}}
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        single = {}
        for L, T in shapes:
            results, _ = _run_batch(args, L, T, 1, run_dir)
            single[(L, T)] = steady_seconds_per_step(results[0])
            print(f"L={L} T={T}: {1000 * single[(L, T)]:.2f} ms/step", flush=True)
        report["environment"] = results[0]["environment"]
        report["max_gpu_memory_bytes"] = results[0]["max_gpu_memory_bytes"]
        report["seconds_per_step"] = {f"{L}:{T}": s for (L, T), s in single.items()}

        heaviest = max(shapes, key=lambda shape: shape[0] * shape[1])
        scaling = {}
        for k in procs:
            results, wall = _run_batch(args, *heaviest, k, run_dir)
            # Steady-state rates; the processes run concurrently, so they add up.
            rate = sum(1 / steady_seconds_per_step(result) for result in results)
            scaling[k] = {"steps_per_sec": rate, "wall_secs": wall,
                          "max_rss": max(result["max_rss"] for result in results)}
            print(f"{k:2d} processes at L={heaviest[0]} T={heaviest[1]}: "
                  f"{rate:.0f} steps/s total", flush=True)
        # Per-process rate at the smallest count (normally one process) is the baseline.
        base_rate = scaling[min(procs)]["steps_per_sec"] / min(procs)
        for k, row in scaling.items():
            row["speedup_vs_one"] = row["steps_per_sec"] / base_rate
        report["concurrency"] = {"shape": f"{heaviest[0]}:{heaviest[1]}",
                                 "by_processes": scaling}

    coefficients = fit_seconds_per_step(single)
    report["time_model"] = {"form": "c0 + c1*L + c2*L*T", "coefficients": coefficients.tolist()}
    if args.sweep:
        speedup = scaling[args.per_gpu]["speedup_vs_one"]
        report["estimate"] = estimate(
            yaml.safe_load(args.sweep.read_text()), coefficients, speedup, args.expected_steps
        )
        est = report["estimate"]
        print(f"{args.sweep.name}: {est['runs']} runs, "
              f"{est['gpu_hours_at_expected_steps']:.1f} GPU-hours at "
              f"{args.expected_steps} steps/run, "
              f"{est['gpu_hours_at_full_budget']:.1f} at the full budget "
              f"({args.per_gpu} per GPU, speedup {speedup:.1f}x)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"wrote {args.output}", flush=True)
    return report


if __name__ == "__main__":
    main()
