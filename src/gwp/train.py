"""Group word problems: input x_1..x_T in G, target at t is the prefix product x_1 x_2 ... x_t.
Groups: Z2 (parity), S3 (solvable, non-abelian), A5 (smallest non-solvable).
"""
import argparse
import itertools
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def perm_group(n, even_only=False):
    els = []
    for p in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        if even_only and inv % 2:
            continue
        els.append(p)
    idx = {p: i for i, p in enumerate(els)}
    # product convention: (g*h)(i) = h[g[i]]  -> apply g first then h ("left to right")
    tab = np.zeros((len(els), len(els)), dtype=np.int64)
    for i, g in enumerate(els):
        for j, h in enumerate(els):
            tab[i, j] = idx[tuple(h[g[k]] for k in range(n))]
    ident = idx[tuple(range(n))]
    sign = np.array([sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j]) % 2 for p in els])
    return tab, ident, els, sign


def get_group(name):
    if name == "Z2":
        tab = np.array([[0, 1], [1, 0]]); return tab, 0, [(0,), (1,)], np.array([0, 1])
    if name == "S3":
        return perm_group(3)
    if name == "A5":
        return perm_group(5, even_only=True)
    if name == "S5":
        return perm_group(5)
    raise ValueError(name)


def prefix_products(x, tab, ident):
    """x: [B,T] numpy int; returns [B,T] prefix products."""
    B, T = x.shape
    y = np.empty_like(x)
    cur = np.full(B, ident)
    for t in range(T):
        cur = tab[cur, x[:, t]]
        y[:, t] = cur
    return y


def window_products(x, tab, ident, w):
    """product of x[t-w+1..t] (clipped at start) for every t."""
    B, T = x.shape
    out = np.empty_like(x)
    for t in range(T):
        cur = np.full(B, ident)
        for s in range(max(0, t - w + 1), t + 1):
            cur = tab[cur, x[:, s]]
        out[:, t] = cur
    return out


def sample(B, T, n, rng):
    return rng.integers(0, n, size=(B, T))


def run(model, x, hooks=None, offset=0):
    """Prepend BOS (token id = vocab-1) and return logits for the T real positions.
    NOTE: hooked activations have T+1 positions; real position t is index t+1."""
    if not torch.is_tensor(x): x = torch.tensor(x)
    bos = torch.full((x.shape[0], 1), model.emb.num_embeddings - 1, dtype=x.dtype)
    return model(torch.cat([bos, x], 1), hooks, offset=offset)[:, 1:]


class WarmupCosineSchedule:
    def __init__(self, optimizer, base_lr, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.last_step = -1

    def set_step(self, step):
        warmup = min(1.0, step / max(1, self.warmup_steps))
        progress = step / max(1, self.total_steps - 1)
        lr = self.base_lr * warmup * 0.5 * (1 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.last_step = step
        return lr

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state):
        expected = (self.base_lr, self.warmup_steps, self.total_steps)
        actual = (state["base_lr"], state["warmup_steps"], state["total_steps"])
        if actual != expected:
            raise ValueError(f"scheduler configuration mismatch: {actual} != {expected}")
        self.last_step = state["last_step"]


def _git_state():
    root = Path(__file__).resolve().parent.parent
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "-C", str(root), "branch", "--show-current"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "branch": branch, "status_porcelain": status}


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
        "train_seed": a.seed,
        "eval_seed": 10_000 + a.seed,
        "run_dir": str(Path(a.run_dir).expanduser().resolve()),
        "init_checkpoint": (
            str(Path(a.init).expanduser().resolve()) if a.init else None
        ),
    }


def _checkpoint_payload(
    name,
    config,
    git_state,
    model,
    optimizer,
    scheduler,
    train_rng,
    next_step,
    Tcur,
    log,
    elapsed_secs,
):
    return {
        "schema_version": 1,
        "name": name,
        "config": config,
        "git": git_state,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_rng_state": train_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "next_step": next_step,
        "Tcur": Tcur,
        "log": log,
        "elapsed_secs": elapsed_secs,
    }


def train(a):
    from model import Transformer

    config = _resolved_config(a)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(config["train_seed"])
    tab, ident, _, _ = get_group(a.group)
    n = len(tab)
    model = Transformer(
        n + 1,
        n,
        d=a.d,
        L=a.L,
        H=a.H,
        d_mlp=a.dmlp,
        max_T=max(a.Ttest, a.T) + 1,
        pos=a.pos,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98)
    )
    scheduler = WarmupCosineSchedule(
        optimizer, a.lr, a.warmup_steps, a.steps
    )
    run_dir = Path(a.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"{a.group}_L{a.L}_d{a.d}_T{a.T}_s{a.seed}{a.tag}"
    checkpoint_path = run_dir / f"{name}.pt"
    config_path = run_dir / f"{name}.config.json"
    result_path = run_dir / f"{name}.json"
    git_state = _git_state()
    next_step = 0
    Tcur = a.Tcur0 if a.curric else a.T
    log = []
    elapsed_before = 0.0

    if a.resume:
        checkpoint_path = Path(a.resume).expanduser().resolve()
        saved = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if saved.get("schema_version") != 1:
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
        elapsed_before = saved["elapsed_secs"]
        if scheduler.last_step != next_step - 1:
            raise ValueError("checkpoint scheduler and step are inconsistent")
    else:
        collisions = [path for path in (checkpoint_path, config_path, result_path) if path.exists()]
        if collisions and not a.overwrite:
            raise FileExistsError(f"run artifacts already exist: {collisions}")
        if a.init:
            model.load_state_dict(load_model_state(Path(a.init).expanduser().resolve()))
        _atomic_json_dump(
            {
                "schema_version": 1,
                "name": name,
                "config": config,
                "git": git_state,
            },
            config_path,
        )

    stop_after = a.stop_after if a.stop_after is not None else a.steps
    if stop_after < next_step or stop_after > a.steps:
        raise ValueError("stop-after must be between next_step and steps")

    started = time.time()
    for step in range(next_step, stop_after):
        lr = scheduler.set_step(step)
        batch_size = min(a.B * a.T // Tcur, 1024)
        x = sample(batch_size, Tcur, n, train_rng)
        y = prefix_products(x, tab, ident)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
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
            entry = {
                "step": step,
                "loss": loss.item(),
                "acc": accuracy.mean().item(),
                "Tcur": Tcur,
                "lr": lr,
            }
            log.append(entry)
            print(
                step,
                f"loss {loss.item():.4f} acc {accuracy.mean():.3f} "
                f"first<.9 at {first_below} Tcur {Tcur} "
                f"{elapsed_before + time.time() - started:.0f}s",
                flush=True,
            )
        if completed % a.checkpoint_every == 0 or completed == stop_after:
            elapsed = elapsed_before + time.time() - started
            _atomic_torch_save(
                _checkpoint_payload(
                    name,
                    config,
                    git_state,
                    model,
                    optimizer,
                    scheduler,
                    train_rng,
                    completed,
                    Tcur,
                    log,
                    elapsed,
                ),
                checkpoint_path,
            )

    if stop_after < a.steps:
        return {
            "status": "stopped",
            "name": name,
            "checkpoint": str(checkpoint_path),
            "next_step": stop_after,
        }

    model.eval()
    eval_rng = np.random.default_rng(config["eval_seed"])
    accuracies = []
    with torch.no_grad():
        for _ in range(a.eval_batches):
            x = sample(a.eval_batch_size, a.Ttest, n, eval_rng)
            y = prefix_products(x, tab, ident)
            output = run(model, torch.from_numpy(x))
            accuracies.append(
                (output.argmax(-1) == torch.from_numpy(y)).float().mean(0).numpy()
            )
    accuracy = np.mean(accuracies, 0)

    def break_at(threshold):
        bad = np.where(accuracy[: a.T] < threshold)[0]
        return int(bad[0]) if len(bad) else a.T

    elapsed = elapsed_before + time.time() - started
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        **config,
        "schema_version": 1,
        "status": "completed",
        "name": name,
        "git": git_state,
        "checkpoint": str(checkpoint_path),
        "pos_acc": accuracy.tolist(),
        "break99": break_at(0.99),
        "break90": break_at(0.90),
        "acc_in": float(accuracy[: a.T].mean()),
        "acc_extrap": (
            float(accuracy[a.T :].mean()) if a.Ttest > a.T else None
        ),
        "log": log,
        "secs": elapsed,
        "max_rss": max_rss,
        "max_rss_unit": "bytes" if os.uname().sysname == "Darwin" else "KiB",
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "Tcur_final": Tcur,
    }
    _atomic_json_dump(result, result_path)
    print(
        name,
        "break99",
        result["break99"],
        "break90",
        result["break90"],
        "acc_in",
        result["acc_in"],
        "acc_extrap",
        result["acc_extrap"],
    )
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="A5")
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--dmlp", type=int, default=512)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--Ttest", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos", choices=("rope", "learned", "none"), default="rope")
    ap.add_argument("--tag", default="")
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
    ap.add_argument("--stop-after", type=int)
    ap.add_argument(
        "--run-dir",
        default=str(Path(__file__).resolve().parent / "runs"),
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
