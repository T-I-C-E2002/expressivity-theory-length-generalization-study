"""Train a transformer on a group word problem.

    python -m gwp.train --group A5 --L 2 --T 16 --curric 0 --device cuda

Checkpoints (schema 2) hold the model, optimizer, schedule, curriculum, RNG and plateau state,
so a run resumes exactly with --resume. Every --eval-every steps the model is scored per position
on a fixed in-distribution set (length T, its own RNG stream), which feeds the plateau rule:
stop when no trained position has improved its best accuracy by more than --min-delta for
--patience steps.
"""
import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gwp.groups import get_group, prefix_products, run, sample
from gwp.model import Transformer

SCHEMA_VERSION = 2
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "runs"


class WarmupSchedule:
    """Linear warmup, then cosine decay to zero over `total_steps` or a constant rate."""

    def __init__(self, optimizer, base_lr, warmup_steps, total_steps, kind="cosine"):
        if kind not in {"cosine", "constant"}:
            raise ValueError(f"unknown schedule: {kind}")
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.kind = kind
        self.last_step = -1

    def set_step(self, step):
        warmup = min(1.0, step / max(1, self.warmup_steps))
        if self.kind == "cosine":
            progress = step / max(1, self.total_steps - 1)
            lr = self.base_lr * warmup * 0.5 * (1 + math.cos(math.pi * progress))
        else:
            lr = self.base_lr * warmup
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.last_step = step
        return lr

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "kind": self.kind,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state):
        expected = (self.base_lr, self.warmup_steps, self.total_steps, self.kind)
        actual = (
            state["base_lr"], state["warmup_steps"], state["total_steps"], state["kind"]
        )
        if actual != expected:
            raise ValueError(f"scheduler configuration mismatch: {actual} != {expected}")
        self.last_step = state["last_step"]


def _git_state():
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    try:
        return {
            "commit": git("rev-parse", "HEAD").strip(),
            "branch": git("branch", "--show-current").strip(),
            "status_porcelain": git("status", "--porcelain").splitlines(),
        }
    except (OSError, subprocess.CalledProcessError):
        return None


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps requested but MPS is not available")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported device: {name}")
    return device


def configure_determinism(device, deterministic):
    """Make CUDA runs repeatable. Must run before the first CUDA kernel of the process."""
    if device.type != "cuda":
        return
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = not deterministic
    torch.backends.cudnn.allow_tf32 = not deterministic
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = False


def environment(device):
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
        env["device_name"] = torch.cuda.get_device_name(device)
        env["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        env["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    return env


def _atomic_torch_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _atomic_json_dump(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_model_state(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(saved, dict) and "model_state" in saved:
        return saved["model_state"]
    return saved


def build_model(config):
    """Construct the (untrained) model a run configuration describes."""
    n = len(get_group(config["group"])[0])
    return Transformer(
        n + 1,
        n,
        d=config["d"],
        L=config["L"],
        H=config["H"],
        d_mlp=config["dmlp"],
        max_T=max(config["Ttest"], config["T"]) + 1,
        pos=config["pos"],
    )


def default_name(a):
    return (
        f"{a.group}_L{a.L}_d{a.d}_m{a.dmlp}_T{a.T}_{a.pos}_c{a.curric}_s{a.seed}{a.tag}"
    )


def _resolved_config(a):
    if a.d % a.H:
        raise ValueError("d must be divisible by H")
    if a.pos == "rope" and (a.d // a.H) % 2:
        raise ValueError("RoPE requires an even head dimension")
    if a.steps < 1:
        raise ValueError("steps must be positive")
    if min(a.L, a.d, a.H, a.dmlp, a.T, a.Ttest, a.B) < 1:
        raise ValueError("model, sequence, and batch sizes must be positive")
    if a.Tcur0 < 1 or a.Tcur0 > a.T:
        raise ValueError("Tcur0 must be between 1 and T")
    if a.warmup_steps < 0:
        raise ValueError("warmup-steps cannot be negative")
    if min(a.checkpoint_every, a.log_every, a.eval_batches, a.eval_batch_size) < 1:
        raise ValueError("checkpoint, logging, and evaluation counts must be positive")
    if a.eval_every < 0 or a.track_size < 1:
        raise ValueError("eval-every cannot be negative and track-size must be positive")
    if a.patience < 0 or a.min_delta < 0:
        raise ValueError("patience and min-delta cannot be negative")
    if a.patience and not a.eval_every:
        raise ValueError("--patience needs --eval-every > 0")
    return {
        "group": a.group,
        "L": a.L,
        "d": a.d,
        "H": a.H,
        "dmlp": a.dmlp,
        "T": a.T,
        "Ttest": a.Ttest,
        "steps": a.steps,
        "B": a.B,
        "lr": a.lr,
        "wd": a.wd,
        "schedule": a.schedule,
        "seed": a.seed,
        "pos": a.pos,
        "tag": a.tag,
        "curric": a.curric,
        "offset": a.offset,
        "Tcur0": a.Tcur0,
        "warmup_steps": a.warmup_steps,
        "checkpoint_every": a.checkpoint_every,
        "log_every": a.log_every,
        "eval_batches": a.eval_batches,
        "eval_batch_size": a.eval_batch_size,
        "eval_every": a.eval_every,
        "track_size": a.track_size,
        "patience": a.patience,
        "min_delta": a.min_delta,
        "device": a.device,
        "deterministic": a.deterministic,
        "train_seed": a.seed,
        "eval_seed": 10_000 + a.seed,
        "track_seed": 20_000 + a.seed,
        "run_dir": str(Path(a.run_dir).expanduser().resolve()),
        "init_checkpoint": (
            str(Path(a.init).expanduser().resolve()) if a.init else None
        ),
    }


def _per_position_accuracy(model, x, y, batch_size):
    """Mean accuracy per position over a fixed set; x and y are tensors on the model device."""
    correct = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            output = run(model, x[start:start + batch_size])
            correct.append((output.argmax(-1) == y[start:start + batch_size]).float())
    return torch.cat(correct).mean(0).cpu().numpy()


def train(a):
    config = _resolved_config(a)
    device = resolve_device(a.device)
    configure_determinism(device, a.deterministic)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(config["train_seed"])
    tab, ident, _, _ = get_group(a.group)
    n = len(tab)
    # Initialize on CPU so every device starts from the same weights, then move.
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98)
    )
    scheduler = WarmupSchedule(optimizer, a.lr, a.warmup_steps, a.steps, a.schedule)
    run_dir = Path(a.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    name = a.name or default_name(a)
    checkpoint_path = run_dir / f"{name}.pt"
    config_path = run_dir / f"{name}.config.json"
    result_path = run_dir / f"{name}.json"
    git_state = _git_state()
    env = environment(device)
    next_step = 0
    Tcur = a.Tcur0 if a.curric else a.T
    log = []
    eval_log = []
    timing = []  # [step, seconds since the run began], at every log step
    best_acc = np.zeros(a.T)
    last_improved = 0
    elapsed_before = 0.0

    if a.resume:
        checkpoint_path = Path(a.resume).expanduser().resolve()
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema")
        comparison_config = dict(config)
        comparison_config["run_dir"] = saved["config"]["run_dir"]
        comparison_config["init_checkpoint"] = saved["config"]["init_checkpoint"]
        if saved["config"] != comparison_config:
            raise ValueError("resume configuration does not match checkpoint")
        config = saved["config"]
        name = saved["name"]
        run_dir = checkpoint_path.parent
        config_path = run_dir / f"{name}.config.json"
        result_path = run_dir / f"{name}.json"
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        train_rng.bit_generator.state = saved["train_rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        next_step = saved["next_step"]
        Tcur = saved["Tcur"]
        log = saved["log"]
        eval_log = saved["eval_log"]
        timing = saved["timing"]
        best_acc = np.asarray(saved["plateau"]["best_acc"])
        last_improved = saved["plateau"]["last_improved"]
        elapsed_before = saved["elapsed_secs"]
        if scheduler.last_step != next_step - 1:
            raise ValueError("checkpoint scheduler and step are inconsistent")
    else:
        collisions = [p for p in (checkpoint_path, config_path, result_path) if p.exists()]
        if collisions and not a.overwrite:
            raise FileExistsError(f"run artifacts already exist: {collisions}")
        if a.init:
            model.load_state_dict(load_model_state(Path(a.init).expanduser().resolve()))
        _atomic_json_dump(
            {
                "schema_version": SCHEMA_VERSION,
                "name": name,
                "config": config,
                "git": git_state,
                "environment": env,
            },
            config_path,
        )

    track_x = track_y = None
    if a.eval_every:
        track_rng = np.random.default_rng(config["track_seed"])
        xs = sample(a.track_size, a.T, n, track_rng)
        track_x = torch.from_numpy(xs).to(device)
        track_y = torch.from_numpy(prefix_products(xs, tab, ident)).to(device)

    def save(completed, stop_reason):
        _atomic_torch_save(
            {
                "schema_version": SCHEMA_VERSION,
                "name": name,
                "config": config,
                "git": git_state,
                "environment": env,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "train_rng_state": train_rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "next_step": completed,
                "Tcur": Tcur,
                "log": log,
                "eval_log": eval_log,
                "timing": timing,
                "plateau": {"best_acc": best_acc.tolist(), "last_improved": last_improved},
                "stop_reason": stop_reason,
                "elapsed_secs": elapsed_before + time.time() - started,
            },
            checkpoint_path,
        )

    stop_after = a.stop_after if a.stop_after is not None else a.steps
    if stop_after < next_step or stop_after > a.steps:
        raise ValueError("stop-after must be between next_step and steps")

    started = time.time()
    completed = next_step
    stop_reason = None
    for step in range(next_step, stop_after):
        lr = scheduler.set_step(step)
        batch_size = min(a.B * a.T // Tcur, 1024)
        x = sample(batch_size, Tcur, n, train_rng)
        y = prefix_products(x, tab, ident)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        offset = (
            int(train_rng.integers(0, model.max_T - Tcur))
            if a.pos == "learned" and a.offset
            else 0
        )
        output = run(model, x, offset=offset)
        loss = F.cross_entropy(output.reshape(-1, n), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed = step + 1

        if a.curric and step % 25 == 0:
            frontier_accuracy = (output.argmax(-1) == y).float().mean(0)
            if frontier_accuracy.mean() > 0.97 and Tcur < a.T:
                Tcur = min(a.T, Tcur + max(1, Tcur // 4))
        if step % a.log_every == 0:
            accuracy = (output.argmax(-1) == y).float().mean(0)
            below = (accuracy < 0.9).nonzero()
            first_below = int(below[0].item()) if len(below) else -1
            log.append(
                {
                    "step": step,
                    "loss": loss.item(),
                    "acc": accuracy.mean().item(),
                    "Tcur": Tcur,
                    "lr": lr,
                }
            )
            # loss.item() above synchronizes the device, so this time is accurate.
            timing.append([step, elapsed_before + time.time() - started])
            print(
                step,
                f"loss {loss.item():.4f} acc {accuracy.mean():.3f} "
                f"first<.9 at {first_below} Tcur {Tcur} "
                f"{elapsed_before + time.time() - started:.0f}s",
                flush=True,
            )
        if a.eval_every and completed % a.eval_every == 0:
            acc = _per_position_accuracy(model, track_x, track_y, a.eval_batch_size)
            trained = min(Tcur, a.T)
            if np.any(acc[:trained] > best_acc[:trained] + a.min_delta):
                last_improved = completed
            best_acc = np.maximum(best_acc, acc)
            eval_log.append({"step": completed, "Tcur": Tcur, "pos_acc": acc.tolist()})
            if a.patience and completed - last_improved >= a.patience:
                stop_reason = "plateau"
        if stop_reason or completed % a.checkpoint_every == 0 or completed == stop_after:
            save(completed, stop_reason)
        if stop_reason:
            break

    if stop_reason is None and completed < a.steps:
        return {
            "status": "stopped",
            "name": name,
            "checkpoint": str(checkpoint_path),
            "next_step": completed,
        }
    stop_reason = stop_reason or "budget"

    model.eval()
    eval_rng = np.random.default_rng(config["eval_seed"])
    accuracies = []
    with torch.no_grad():
        for _ in range(a.eval_batches):
            x = sample(a.eval_batch_size, a.Ttest, n, eval_rng)
            y = prefix_products(x, tab, ident)
            output = run(model, torch.from_numpy(x).to(device))
            accuracies.append(
                (output.argmax(-1).cpu() == torch.from_numpy(y)).float().mean(0).numpy()
            )
    accuracy = np.mean(accuracies, 0)

    def break_at(threshold):
        bad = np.where(accuracy[: a.T] < threshold)[0]
        return int(bad[0]) if len(bad) else a.T

    elapsed = elapsed_before + time.time() - started
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        **config,
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "stop_reason": stop_reason,
        "steps_completed": completed,
        "name": name,
        "git": git_state,
        "environment": env,
        "checkpoint": str(checkpoint_path),
        "pos_acc": accuracy.tolist(),
        "trained_pos_acc": eval_log[-1]["pos_acc"] if eval_log else None,
        "break99": break_at(0.99),
        "break90": break_at(0.90),
        "acc_in": float(accuracy[: a.T].mean()),
        "acc_extrap": (
            float(accuracy[a.T :].mean()) if a.Ttest > a.T else None
        ),
        "log": log,
        "eval_log": eval_log,
        "timing": timing,
        "secs": elapsed,
        "max_rss": max_rss,
        "max_rss_unit": "bytes" if os.uname().sysname == "Darwin" else "KiB",
        "max_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "Tcur_final": Tcur,
    }
    _atomic_json_dump(result, result_path)
    print(
        name,
        "stop", stop_reason,
        "steps", completed,
        "break99", result["break99"],
        "break90", result["break90"],
        "acc_in", result["acc_in"],
        "acc_extrap", result["acc_extrap"],
    )
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", default="A5", choices=("Z2", "S3", "A5", "S5"))
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--dmlp", type=int, default=512)
    ap.add_argument("--T", type=int, default=64, help="training length")
    ap.add_argument("--Ttest", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000, help="step budget")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos", choices=("rope", "learned", "none"), default="rope")
    ap.add_argument("--tag", default="")
    ap.add_argument("--name", default="", help="override the run name")
    ap.add_argument("--curric", type=int, choices=(0, 1), default=1)
    ap.add_argument("--offset", type=int, choices=(0, 1), default=1)
    ap.add_argument("--init", default="", help="initialize model weights from a checkpoint")
    ap.add_argument("--resume", default="", help="resume a complete training checkpoint")
    ap.add_argument("--Tcur0", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="score the fixed in-distribution set every N steps (0 = never)")
    ap.add_argument("--track-size", type=int, default=2048,
                    help="sequences in the fixed in-distribution set")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after N steps without improvement (0 = never)")
    ap.add_argument("--min-delta", type=float, default=0.001,
                    help="accuracy gain on a trained position that counts as improvement")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deterministic", type=int, choices=(0, 1), default=1)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
