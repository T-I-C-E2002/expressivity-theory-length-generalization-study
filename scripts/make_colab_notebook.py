"""Write notebooks/colab_a100.ipynb.

    python scripts/make_colab_notebook.py

Edit the cells here, not in the .ipynb, then regenerate.
"""
import json
import sys
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.strip("\n"),
    })


md("""
# Phase 0 checks and Phase 1 training on a Colab A100

This notebook runs the `gwp` package from the `q2-q3` branch (see `Q2_Q3_PLAN.md`, sections 4 and 5).

**Before you start:** *Runtime → Change runtime type → A100 GPU* (High-RAM if offered).

**Everything is saved to Google Drive** under `DRIVE_ROOT`: runs, checkpoints, the run registry, benchmarks and logs. Colab can disconnect at any time. That is fine: run cells 1–3 again, then launch again, and the sweep skips finished runs and resumes the others from their last checkpoint.

| Cell | What it does | Time |
|---|---|---|
| 1–3 | Settings, GPU check and Drive, get the code | 1–2 min |
| 4 | Test suite, including the two CUDA tests (Phase 0.1/0.2) | ~1 min |
| 5 | 20-run smoke sweep and registry check (Phase 0.3) | ~1 min |
| 6 | Benchmark and GPU-hour estimate (Phase 0.4) | ~10–20 min |
| 7–10 | Choose part of Phase 1, launch it in the background, watch it, stop it | hours |
| 11 | Preview of results (not the registered analysis) | seconds |
""")

code('''
# @title 1. Settings
BRANCH = "q2-q3"  # @param {type:"string"}
REPO_URL = "https://github.com/T-I-C-E2002/expressivity-theory-length-generalization-study.git"  # @param {type:"string"}
# Leave CODE_ZIP empty to clone BRANCH. Otherwise give the Drive path of a zip made on your
# machine with:  git archive --format=zip -o gwp-q2-q3.zip q2-q3
CODE_ZIP = ""  # @param {type:"string"}
DRIVE_ROOT = "/content/drive/MyDrive/gwp"  # @param {type:"string"}

import json, os, pathlib, shutil, signal, subprocess, sys, time, zipfile
from collections import Counter

CODE = pathlib.Path("/content/gwp-code")
ARTIFACTS = pathlib.Path(DRIVE_ROOT) / "artifacts"


def sh(*cmd, check=True, cwd=None):
    """Run a command, streaming its output into the cell."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=str(CODE / "src"))
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, cwd=cwd or CODE, env=env)
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if check and process.returncode:
        raise RuntimeError(f"command failed with exit code {process.returncode}")
    return process.returncode
''')

code('''
# @title 2. GPU check and Google Drive
import torch

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > A100 GPU"
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv"], capture_output=True, text=True).stdout)
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
      f"{torch.cuda.get_device_name(0)}, {os.cpu_count()} CPUs")
if "A100" not in torch.cuda.get_device_name(0):
    print("WARNING: this is not an A100; timings and estimates will differ.")

from google.colab import drive
drive.mount("/content/drive")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
print("artifacts:", ARTIFACTS)
''')

code('''
# @title 3. Get the code and install it
if CODE_ZIP:
    shutil.rmtree(CODE, ignore_errors=True)
    CODE.mkdir(parents=True)
    with zipfile.ZipFile(CODE_ZIP) as archive:
        archive.extractall(CODE)
        # git archive stores the commit id as the zip comment.
        commit = archive.comment.decode() or "unknown (zip without commit id)"
    source = f"zip {CODE_ZIP}"
else:
    if (CODE / ".git").exists():
        sh("git", "fetch", "origin", BRANCH)
        sh("git", "checkout", BRANCH)
        sh("git", "reset", "--hard", f"origin/{BRANCH}")
    else:
        shutil.rmtree(CODE, ignore_errors=True)
        sh("git", "clone", "--branch", BRANCH, "--single-branch", REPO_URL, CODE, cwd="/content")
    commit = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    source = f"{REPO_URL} {BRANCH}"

sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[test]")
if str(CODE / "src") not in sys.path:
    sys.path.insert(0, str(CODE / "src"))

session = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "source": source,
    "commit": commit,
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
}
with open(ARTIFACTS / "colab_sessions.jsonl", "a") as handle:
    handle.write(json.dumps(session) + "\\n")
print(json.dumps(session, indent=2))
print("If you pulled new code into a running session, use Runtime > Restart session, "
      "then run cells 1-3 again.")
''')

code('''
# @title 4. Tests (Phase 0.1 and 0.2: includes the CUDA resume and CPU-vs-CUDA tests)
sh(sys.executable, "-m", "pytest", "-q", "-rs")
''')

code('''
# @title 5. Smoke sweep and registry check (Phase 0.3)
sh(sys.executable, "-m", "gwp.sweep", "configs/phase0_smoke.yaml",
   "--gpus", "0", "--per-gpu", "8", "--root", ARTIFACTS)
sh(sys.executable, "-m", "gwp.sweep", "configs/phase0_smoke.yaml", "--root", ARTIFACTS, "--verify")
''')

code('''
# @title 6. Benchmark and GPU-hour estimate (Phase 0.4)
BENCH_STEPS = 1000  # @param {type:"integer"}
RERUN_BENCHMARK = False  # @param {type:"boolean"}

latest = ARTIFACTS / "benchmarks" / "latest.txt"
if RERUN_BENCHMARK or not latest.exists():
    output = ARTIFACTS / "benchmarks" / f"colab-{time.strftime('%Y%m%d-%H%M%S')}.json"
    sh(sys.executable, "-m", "gwp.benchmark", "--device", "cuda", "--gpu", "0",
       "--steps", BENCH_STEPS, "--procs", f"1,2,4,8,{min(12, os.cpu_count())},16",
       "--sweep", "configs/phase1.yaml", "--output", output)
    latest.write_text(str(output))
BENCH = json.loads(pathlib.Path(latest.read_text()).read_text())
print("benchmark:", latest.read_text())
print("\\nms per step, one process:")
for shape, seconds in sorted(BENCH["seconds_per_step"].items()):
    print(f"  L:T = {shape:6s} {1000 * seconds:6.2f}")
print("\\nprocesses sharing the GPU (heaviest shape):")
scaling = BENCH["concurrency"]["by_processes"]
for k, row in sorted(scaling.items(), key=lambda item: int(item[0])):
    print(f"  {int(k):2d}: {row['steps_per_sec']:7.0f} steps/s, speedup {row['speedup_vs_one']:.1f}x")
BEST_K = int(max(scaling, key=lambda k: scaling[k]["steps_per_sec"]))
print(f"\\nbest processes per GPU: {BEST_K}")
''')

md("""
### Choosing part of Phase 1

One A100 will probably not finish all 2,280 runs in reasonable time; cell 7 prints the estimate for whatever you select. Suggested order. Copy a line into `FILTER` (a regular expression on run names):

```
A. Decision D1 preview (30 runs):          ^A5_L[23]_d64_m512_T(8|16|32)_rope_c0_s[0-4]$
B. A5 and S3 main grid (480 runs):         ^(A5|S3)_L\\d_d64_m512_T\\d+_rope_c0_s\\d$
C. Z2 and S5 main grid (480 runs):         ^(Z2|S5)_L\\d_d64_m512_T\\d+_rope_c0_s\\d$
D. Curriculum control (960 runs):          _c1_
E. Width and positional controls (360):    ^A5_L[23]_(d128|d64_m(128|2048|4096))|_(learned|none)_
```

B includes A. An empty `FILTER` selects every run. All stages share one sweep directory, so finished runs are never repeated.
""")


code('''
# @title 7. Choose what to run
SWEEP = "configs/phase1.yaml"  # @param {type:"string"}
FILTER = "^A5_L[23]_d64_m512_T(8|16|32)_rope_c0_s[0-4]$"  # @param {type:"string"}
PER_GPU = 0  # @param {type:"integer"}
EXPECTED_STEPS = 60000  # @param {type:"integer"}

import numpy as np
import yaml
from gwp import benchmark as gbench
from gwp import sweep as gsweep
from gwp import train as gtrain

K = PER_GPU or BEST_K
SPEC = yaml.safe_load((CODE / SWEEP).read_text())
RUNS = gsweep.select(gsweep.expand(SPEC), FILTER)
RUN_DIR = ARTIFACTS / "sweeps" / SPEC["name"] / "runs"
states = Counter(gsweep.run_state(RUN_DIR, name) for name in RUNS)
coefficients = np.array(BENCH["time_model"]["coefficients"])
speedup = BENCH["concurrency"]["by_processes"][str(K)]["speedup_vs_one"] if str(K) in BENCH["concurrency"]["by_processes"] else 1.0


def hours(step_cap):
    total = 0.0
    for name, run_args in RUNS.items():
        if gsweep.run_state(RUN_DIR, name) == "done":
            continue
        namespace = gtrain.parse_args(gsweep.to_argv(run_args))
        total += min(namespace.steps, step_cap) * gbench.predict(coefficients, namespace.L, namespace.T)
    return total / speedup / 3600


print(f"{SPEC['name']}: {len(RUNS)} runs selected, {dict(states)}")
print(f"{K} processes on the GPU (speedup {speedup:.1f}x)")
print(f"remaining: ~{hours(EXPECTED_STEPS):.1f} h if runs stop near {EXPECTED_STEPS} steps, "
      f"~{hours(float('inf')):.1f} h at the full step budget")
print("examples:", *list(RUNS)[:3], sep="\\n  ")
''')

code('''
# @title 8. Launch in the background
PID_FILE = ARTIFACTS / "sweep.pid"
LOG = ARTIFACTS / f"sweep-{SPEC['name']}.log"


def sweep_pid():
    """PID of a running sweep started from this runtime, or None."""
    try:
        pid = int(PID_FILE.read_text())
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ValueError):
        return None
    return pid if b"gwp.sweep" in cmdline else None


if sweep_pid():
    print(f"a sweep is already running (pid {sweep_pid()}); use cell 10 to stop it first")
else:
    command = [sys.executable, "-m", "gwp.sweep", SWEEP, "--gpus", "0", "--per-gpu", str(K),
               "--root", str(ARTIFACTS), "--filter", FILTER]
    with open(LOG, "a") as log:
        log.write(f"\\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\\n")
        process = subprocess.Popen(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONPATH=str(CODE / "src")),
                                   start_new_session=True)
    PID_FILE.write_text(str(process.pid))
    print(f"started pid {process.pid}; log: {LOG}")
    print("Keep this tab open. If Colab disconnects, run cells 1-3 and 7-8 again to resume.")
''')

code('''
# @title 9. Progress (run again to refresh)
pid = sweep_pid()
states = Counter(gsweep.run_state(RUN_DIR, name) for name in RUNS)
print("sweep:", f"running (pid {pid})" if pid else "not running")
print("selected runs:", dict(states), f"-> {states.get('done', 0)}/{len(RUNS)} done")
registry = ARTIFACTS / "registry.jsonl"
if registry.exists():
    entries = [json.loads(line) for line in registry.read_text().splitlines()]
    mine = [e for e in entries if e["sweep"] == SPEC["name"]]
    print("registry for this sweep:", dict(Counter(e["status"] for e in mine)),
          "| stop reasons:", dict(Counter(e.get("stop_reason") for e in mine if e["status"] == "completed")))
print(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                      "--format=csv"], capture_output=True, text=True).stdout)
if LOG.exists():
    print("".join(LOG.read_text().splitlines(keepends=True)[-15:]))
''')

code('''
# @title 10. Stop the sweep (runs resume on the next launch)
pid = sweep_pid()
if pid:
    os.killpg(pid, signal.SIGTERM)
    for _ in range(120):
        if not sweep_pid():
            break
        time.sleep(1)
    print("stopped" if not sweep_pid() else "still stopping; run this cell again")
else:
    print("no sweep running")
''')

code('''
# @title 11. Preview: where does accuracy break inside the training length?
# A quick look at finished runs, not the registered Phase 1 analysis. c_in is the first
# trained position (inside T) whose in-distribution accuracy is below 0.99.
import pandas as pd

rows = []
for name in RUNS:
    path = RUN_DIR / f"{name}.json"
    if gsweep.run_state(RUN_DIR, name) != "done":
        continue
    r = json.loads(path.read_text())
    acc = np.array(r["trained_pos_acc"] or r["pos_acc"][: r["T"]])
    below = np.flatnonzero(acc < 0.99)
    cover = 2 ** r["L"]
    rows.append({
        "group": r["group"], "L": r["L"], "T": r["T"], "seed": r["seed"],
        "curric": r["curric"], "pos": r["pos"], "d": r["d"], "dmlp": r["dmlp"],
        "stop": r["stop_reason"], "steps": r["steps_completed"], "Tcur_final": r["Tcur_final"],
        "c_in": int(below[0]) if len(below) else r["T"],
        "acc_past_2^L_in_T": float(acc[cover:].mean()) if cover < r["T"] else np.nan,
    })
df = pd.DataFrame(rows)
if df.empty:
    print("no finished runs yet")
else:
    summary = (df.groupby(["group", "curric", "pos", "d", "dmlp", "L", "T"])
                 .agg(runs=("seed", "size"), c_in_median=("c_in", "median"),
                      c_in_min=("c_in", "min"), c_in_max=("c_in", "max"),
                      acc_past_2L=("acc_past_2^L_in_T", "mean"),
                      steps_median=("steps", "median"))
                 .reset_index())
    display(summary)
''')

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_a100.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(notebook, indent=1) + "\n")
print("wrote", out, len(cells), "cells")
