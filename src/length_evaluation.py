"""Test a trained model on every possible input of each given length.

    python src/length_evaluation.py --checkpoint run.pt --output eval.json --lengths 1 2 3

For a group of size |G| a length n has |G|^n inputs, all of which are run, so results are exact
rather than sampled. Feasible only for short lengths (A5: n <= 3 or 4). The checkpoint is loaded
with model_checkpoint.load_checkpoint_model.
"""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from groups import get_group, prefix_products, run
from model_checkpoint import load_checkpoint_model, sha256


def _batches(iterable, batch_size):
    iterator = iter(iterable)
    while batch := list(itertools.islice(iterator, batch_size)):
        yield np.asarray(batch, dtype=np.int64)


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
        "checkpoint_sha256": sha256(checkpoint_path),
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
