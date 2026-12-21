"""Exhaustive check of a finite-group checkpoint on every input of one length, with logit margins.

The domain G^N is split by its first token into |G| shards, each enumerated in lexicographic
order (the order of itertools.product) by vectorized base-|G| decoding. A shard result records,
per position, the error count and the smallest margin over correct cells, where
margin = logit[target] - max_{other} logit (positive iff the cell is correct, ties count as wrong),
plus every wrong cell. Shards are independent, so a long run can resume shard by shard.

Used by scripts/exhaustive_check.py (experiment q3-k2-exhaustive-001, Q3_PLAN.md section 4).
"""
import numpy as np
import torch

from gwp.groups import prefix_products, run


def decode(indices, length, base):
    """Lexicographic base-`base` digits of `indices` (most significant first), shape [B, length]."""
    indices = np.asarray(indices, dtype=np.int64)
    out = np.empty((len(indices), length), dtype=np.int64)
    rest = indices.copy()
    for position in range(length - 1, -1, -1):
        out[:, position] = rest % base
        rest //= base
    return out


def margins(logits, targets):
    """logit[target] minus the largest other logit, for every cell. logits [B,T,n], targets [B,T]."""
    target_logit = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    others = logits.scatter(-1, targets.unsqueeze(-1), float("-inf"))
    return target_logit - others.max(dim=-1).values


def check_shard(model, table, identity, length, first, chunk=65536):
    """All sequences of `length` starting with token `first`. Returns a dict of numpy arrays."""
    base = len(table)
    total = base ** (length - 1)
    device = model.emb.weight.device
    errors = np.zeros(length, dtype=np.int64)
    min_margin_correct = np.full(length, np.inf)
    min_margin_all = np.full(length, np.inf)
    wrong = []
    seen = 0
    with torch.no_grad():
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            x = decode(np.arange(first * total + start, first * total + stop), length, base)
            targets = prefix_products(x, table, identity)
            logits = run(model, torch.from_numpy(x).to(device)).float()
            if not torch.isfinite(logits).all():
                raise ValueError(f"nonfinite logits in shard {first}")
            m = margins(logits, torch.from_numpy(targets).to(device)).cpu().numpy().astype(np.float64)
            ok = m > 0
            errors += (~ok).sum(axis=0)
            min_margin_all = np.minimum(min_margin_all, m.min(axis=0))
            masked = np.where(ok, m, np.inf)
            min_margin_correct = np.minimum(min_margin_correct, masked.min(axis=0))
            rows, cols = np.nonzero(~ok)
            if len(rows):
                predictions = logits.argmax(-1).cpu().numpy()
                wrong.append(np.stack([x[rows] @ (base ** np.arange(length - 1, -1, -1)),
                                       cols, targets[rows, cols], predictions[rows, cols]], axis=1))
            seen += stop - start
    if seen != total:
        raise AssertionError(f"shard {first}: enumerated {seen} of {total}")
    return {
        "first": np.int64(first),
        "sequences": np.int64(total),
        "errors": errors,
        "min_margin_correct": min_margin_correct,
        "min_margin_all": min_margin_all,
        # columns: sequence index (lexicographic over G^length), position, target, prediction
        "wrong": np.concatenate(wrong) if wrong else np.zeros((0, 4), dtype=np.int64),
    }


def merge(shards, length, base):
    """Combine the |G| shard results of one length into totals; checks every shard is present once."""
    firsts = sorted(int(s["first"]) for s in shards)
    if firsts != list(range(base)):
        raise ValueError(f"expected shards 0..{base - 1}, got {firsts}")
    sequences = sum(int(s["sequences"]) for s in shards)
    if sequences != base ** length:
        raise AssertionError(f"merged {sequences} of {base ** length} sequences")
    errors = np.sum([s["errors"] for s in shards], axis=0)
    return {
        "sequences": sequences,
        "errors_per_position": errors.tolist(),
        "position_accuracy": (1 - errors / sequences).tolist(),
        "exact": bool(errors.sum() == 0),
        "min_margin_correct": np.min([s["min_margin_correct"] for s in shards], axis=0).tolist(),
        "min_margin_all": np.min([s["min_margin_all"] for s in shards], axis=0).tolist(),
        "wrong": np.concatenate([s["wrong"] for s in shards]),
    }
