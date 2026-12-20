"""Stream exact finite-group checkpoint evaluation over bounded lengths.

    python -m gwp.evaluate --checkpoint run.pt --output eval.json --lengths 1 2 3

Accepts schema-1 checkpoints (bartu-experiment) and schema-2 checkpoints (gwp.train).
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from gwp.groups import get_group, prefix_products, run
from gwp.train import build_model, resolve_device


def _batches(iterable, batch_size):
    iterator = iter(iterable)
    while batch := list(itertools.islice(iterator, batch_size)):
        yield np.asarray(batch, dtype=np.int64)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_model(checkpoint_path, device="cpu"):
    """Return (model in eval mode, checkpoint dict) for a schema-1 or schema-2 checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") not in (1, 2) or "model_state" not in checkpoint:
        raise ValueError("expected a complete schema-version-1 or -2 checkpoint")
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(resolve_device(device)).eval(), checkpoint


def evaluate(checkpoint_path, lengths, batch_size, max_counterexamples=100, device="cpu"):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    config = checkpoint["config"]
    table, identity, _, _ = get_group(config["group"])
    group_size = len(table)

    results = {}
    with torch.no_grad():
        for length in lengths:
            sequence_count = group_size ** length
            correct_cells = np.zeros(length, dtype=np.int64)
            correct_sequences = 0
            seen = 0
            max_abs_logit = 0.0
            counterexamples = []
            domain = itertools.product(range(group_size), repeat=length)
            for inputs in _batches(domain, batch_size):
                targets = prefix_products(inputs, table, identity)
                logits = run(model, torch.from_numpy(inputs).to(model.emb.weight.device))
                if not torch.isfinite(logits).all():
                    raise ValueError(f"nonfinite logits at length {length}")
                predictions = logits.argmax(dim=-1).cpu().numpy()
                correct = predictions == targets
                correct_cells += correct.sum(axis=0)
                correct_sequences += int(correct.all(axis=1).sum())
                for row in np.flatnonzero(~correct.all(axis=1)):
                    if len(counterexamples) >= max_counterexamples:
                        break
                    counterexamples.append(
                        {
                            "input": inputs[row].tolist(),
                            "target": targets[row].tolist(),
                            "prediction": predictions[row].tolist(),
                            "wrong_positions": np.flatnonzero(~correct[row]).tolist(),
                        }
                    )
                seen += len(inputs)
                max_abs_logit = max(max_abs_logit, float(logits.abs().max()))
            if seen != sequence_count:
                raise AssertionError(f"enumerated {seen} of {sequence_count} sequences")
            results[str(length)] = {
                "sequences": sequence_count,
                "cells": sequence_count * length,
                "correct_sequences": correct_sequences,
                "sequence_accuracy": correct_sequences / sequence_count,
                "correct_cells": int(correct_cells.sum()),
                "cell_accuracy": float(correct_cells.sum() / (sequence_count * length)),
                "position_accuracy": (correct_cells / sequence_count).tolist(),
                "max_abs_logit": max_abs_logit,
                "counterexamples": counterexamples,
            }

    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_step": checkpoint["next_step"],
        "curriculum_length": checkpoint["Tcur"],
        "group": config["group"],
        "group_size": group_size,
        "batch_size": batch_size,
        "device": str(model.emb.weight.device),
        "lengths": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-counterexamples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if any(length < 1 for length in args.lengths):
        raise ValueError("evaluation lengths must be positive")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.max_counterexamples < 0:
        raise ValueError("max-counterexamples cannot be negative")
    result = evaluate(
        args.checkpoint,
        args.lengths,
        args.batch_size,
        args.max_counterexamples,
        args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(result["lengths"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
