"""Expand a sweep file into training runs and execute them, several per GPU.

    python -m gwp.sweep configs/phase1.yaml --dry-run
    python -m gwp.sweep configs/phase1.yaml --gpus 0,1,2,3 --per-gpu 8
    python -m gwp.sweep configs/phase0_smoke.yaml --cpu-workers 4
    python -m gwp.sweep configs/phase1.yaml --verify
    python -m gwp.sweep configs/phase1.yaml --gpus 0 --filter '^A5_L[23]_.*_T(8|16|32)_'

A sweep file has a `name`, shared `base` arguments and a list of `grids`. Each grid may
override `base` and lists values whose cartesian product gives runs. Keys are gwp.train flags
with underscores (eval_every, not --eval-every).

Runs are idempotent: a finished run (result JSON with status "completed") is skipped and a run
with a checkpoint but no result is resumed. Finished and failed runs are appended to the
registry with SHA-256 hashes of their checkpoint and result.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from gwp import train as gtrain

NAME_KEYS = {"group", "L", "d", "dmlp", "T", "pos", "curric", "seed", "tag"}
SRC = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = gtrain.REPO_ROOT / "artifacts"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def to_argv(run_args):
    argv = []
    for key, value in sorted(run_args.items()):
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            continue
        argv.extend([flag, str(value)])
    return argv


def expand(spec):
    """Return {run name: argument dict} for a parsed sweep file."""
    if "name" not in spec or "grids" not in spec:
        raise ValueError("a sweep file needs `name` and `grids`")
    runs = {}
    for index, grid_spec in enumerate(spec["grids"]):
        base = {**spec.get("base", {}), **grid_spec.get("base", {})}
        grid = grid_spec.get("grid", {})
        # The shared base holds defaults that a grid may vary; a grid's own base may not.
        overlap = set(grid_spec.get("base", {})) & set(grid)
        if overlap:
            raise ValueError(f"grid {index} sets {sorted(overlap)} in both base and grid")
        keys = sorted(grid)
        for values in itertools.product(*(grid[key] for key in keys)):
            run_args = {**base, **dict(zip(keys, values))}
            for forbidden in ("run_dir", "resume", "name", "device", "overwrite"):
                if forbidden in run_args:
                    raise ValueError(f"`{forbidden}` is set by the launcher, not the sweep file")
            namespace = gtrain.parse_args(to_argv(run_args))
            name = gtrain.default_name(namespace)
            for key in keys:
                if key not in NAME_KEYS:
                    name += f"_{key}{run_args[key]}"
            if name in runs and runs[name] != run_args:
                raise ValueError(
                    f"two different runs are both named {name}; add a `tag` to one grid's base"
                )
            runs[name] = run_args
    return runs


def select(runs, pattern):
    """Keep the runs whose name matches the regular expression (all runs if it is empty)."""
    if not pattern:
        return runs
    regex = re.compile(pattern)
    return {name: run_args for name, run_args in runs.items() if regex.search(name)}


def run_state(run_dir, name):
    result = run_dir / f"{name}.json"
    if result.exists() and json.loads(result.read_text()).get("status") == "completed":
        return "done"
    if (run_dir / f"{name}.pt").exists():
        return "resume"
    return "new"


def command(run_dir, name, run_args, state, device):
    argv = [
        sys.executable, "-m", "gwp.train",
        *to_argv(run_args),
        "--name", name,
        "--run-dir", str(run_dir),
        "--device", device,
    ]
    if state == "resume":
        argv += ["--resume", str(run_dir / f"{name}.pt")]
    else:
        # A config file without a checkpoint is left by a run that died before its
        # first checkpoint; starting over is safe.
        argv += ["--overwrite"]
    return argv


def append_registry(registry, entry):
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def registry_entry(sweep_name, run_dir, name, run_args, returncode, seconds,
                   interrupted=False):
    checkpoint = run_dir / f"{name}.pt"
    result = run_dir / f"{name}.json"
    completed = returncode == 0 and run_state(run_dir, name) == "done"
    status = "completed" if completed else "interrupted" if interrupted else "failed"
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sweep": sweep_name,
        "name": name,
        "args_sha256": sha256_json(run_args),
        "status": status,
        "returncode": returncode,
        "wall_secs": round(seconds, 3),
        "checkpoint": str(checkpoint) if checkpoint.exists() else None,
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.exists() else None,
        "result": str(result) if result.exists() else None,
        "result_sha256": sha256_file(result) if result.exists() else None,
    }
    if completed:
        summary = json.loads(result.read_text())
        entry.update(
            git_commit=(summary.get("git") or {}).get("commit"),
            stop_reason=summary.get("stop_reason"),
            steps_completed=summary.get("steps_completed"),
        )
    return entry


def slots_from(args):
    if args.gpus:
        gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
        return [
            ({"CUDA_VISIBLE_DEVICES": gpu}, "cuda", f"gpu{gpu}")
            for gpu in gpus
            for _ in range(args.per_gpu)
        ]
    return [({}, "cpu", "cpu") for _ in range(args.cpu_workers)]


def launch(spec, runs, run_dir, registry, slots, limit=None, poll=1.0):
    """Run every unfinished run, at most len(slots) at a time. Returns status counts."""
    pending = [
        (name, run_args) for name, run_args in runs.items()
        if run_state(run_dir, name) != "done"
    ]
    if limit is not None:
        pending = pending[:limit]
    free = list(range(len(slots)))
    active = {}
    counts = Counter()

    def finish(slot, process, name, run_args, handle, started, interrupted=False):
        handle.close()
        entry = registry_entry(
            spec["name"], run_dir, name, run_args, process.returncode,
            time.time() - started, interrupted,
        )
        append_registry(registry, entry)
        counts[entry["status"]] += 1
        print(f"[{entry['status']}] {name} ({slots[slot][2]}, {entry['wall_secs']:.0f}s)",
              flush=True)
        free.append(slot)

    try:
        while pending or active:
            while pending and free:
                slot = free.pop(0)
                name, run_args = pending.pop(0)
                env_extra, device, _ = slots[slot]
                state = run_state(run_dir, name)
                env = dict(os.environ, **env_extra)
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
                )
                handle = (run_dir / f"{name}.log").open("a")
                process = subprocess.Popen(
                    command(run_dir, name, run_args, state, device),
                    stdout=handle, stderr=subprocess.STDOUT, env=env,
                )
                active[slot] = (process, name, run_args, handle, time.time())
            for slot, (process, *rest) in list(active.items()):
                if process.poll() is not None:
                    del active[slot]
                    finish(slot, process, *rest)
            if active:
                time.sleep(poll)
    except KeyboardInterrupt:
        print("interrupted: stopping active runs; they resume from their last checkpoint",
              flush=True)
        for process, *_ in active.values():
            process.send_signal(signal.SIGTERM)
        for slot, (process, *rest) in list(active.items()):
            process.wait()
            finish(slot, process, *rest, interrupted=True)
        raise
    return counts


def verify(spec, runs, run_dir, registry):
    """Check that every finished run's latest registry entry matches the files on disk."""
    latest = {}
    if registry.exists():
        for line in registry.read_text().splitlines():
            entry = json.loads(line)
            if entry["sweep"] == spec["name"]:
                latest[entry["name"]] = entry
    problems = []
    for name, run_args in runs.items():
        if run_state(run_dir, name) != "done":
            continue
        entry = latest.get(name)
        if entry is None or entry["status"] != "completed":
            problems.append(f"{name}: finished on disk but not registered as completed")
            continue
        if entry["args_sha256"] != sha256_json(run_args):
            problems.append(f"{name}: arguments changed since it was registered")
        for kind in ("checkpoint", "result"):
            if sha256_file(run_dir / f"{name}.{'pt' if kind == 'checkpoint' else 'json'}") != entry[f"{kind}_sha256"]:
                problems.append(f"{name}: {kind} differs from its registered hash")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep", type=Path)
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids, e.g. 0,1,2,3")
    ap.add_argument("--per-gpu", type=int, default=8, help="concurrent runs per GPU")
    ap.add_argument("--cpu-workers", type=int, default=1, help="CPU runs when --gpus is empty")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help="artifact root; runs go to <root>/sweeps/<name>/runs")
    ap.add_argument("--registry", type=Path, default=None,
                    help="default: <root>/registry.jsonl")
    ap.add_argument("--limit", type=int, help="launch at most N unfinished runs")
    ap.add_argument("--filter", default="",
                    help="only runs whose name matches this regular expression")
    ap.add_argument("--dry-run", action="store_true", help="list runs and their state only")
    ap.add_argument("--verify", action="store_true", help="check the registry against disk")
    args = ap.parse_args(argv)

    def stop_on_sigterm(signum, frame):
        raise KeyboardInterrupt

    # SIGTERM (e.g. from a notebook's stop cell) shuts down like Ctrl-C: active runs are
    # stopped, registered as interrupted, and resume on the next launch.
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    spec = yaml.safe_load(args.sweep.read_text())
    all_runs = expand(spec)
    runs = select(all_runs, args.filter)
    sweep_dir = args.root / "sweeps" / spec["name"]
    run_dir = sweep_dir / "runs"
    registry = args.registry or args.root / "registry.jsonl"
    states = Counter(run_state(run_dir, name) for name in runs)
    selected = f" (filter matches {len(runs)} of {len(all_runs)})" if args.filter else ""
    print(f"{spec['name']}: {len(runs)} runs{selected} ({dict(states)})", flush=True)

    if args.verify:
        problems = verify(spec, runs, run_dir, registry)
        print("\n".join(problems) if problems else "registry consistent", flush=True)
        return 1 if problems else 0
    if args.dry_run:
        for name in runs:
            print(f"  {run_state(run_dir, name):6s} {name}")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = sweep_dir / "manifest.json"
    manifest.write_text(json.dumps(
        {
            "sweep": spec["name"],
            "sweep_file": str(args.sweep.resolve()),
            "sweep_file_sha256": sha256_file(args.sweep),
            "runs": {name: to_argv(run_args) for name, run_args in all_runs.items()},
        },
        indent=2, sort_keys=True,
    ) + "\n")
    slots = slots_from(args)
    if not slots:
        raise ValueError("no run slots: give --gpus or --cpu-workers >= 1")
    try:
        counts = launch(spec, runs, run_dir, registry, slots, args.limit)
    except KeyboardInterrupt:
        return 130
    print(f"finished: {dict(counts)}", flush=True)
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
