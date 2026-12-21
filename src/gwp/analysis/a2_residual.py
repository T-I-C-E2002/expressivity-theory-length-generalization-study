"""Preregistered residual-state experiment for the A5 L2 checkpoint (a2 gate G9).

Moved from expressivity-theory/a5_residual_experiment.py on bartu-experiment@2c73909;
only the two model/group imports changed.

The script has separate commands for freezing data partitions, persisting
retrospective behavioral diagnostics, and running the frozen activation study.
Partition generation never executes the model.
"""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from gwp.groups import get_group, prefix_products, run
from gwp.model import Transformer, cache_hooks


PARTITION_NAMES = ("discovery", "alignment_selection", "causal_evaluation", "reserved")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_bytes(*parts):
    text = "|".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("ascii")).digest()


def _hash_int(*parts):
    return int.from_bytes(_hash_bytes(*parts)[:8], "big")


def _atomic_json_dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _git_revision():
    root = Path(__file__).resolve().parent.parent
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_partition_manifest(table, checkpoint_path, namespace, split_counts=(30, 10, 10, 10)):
    """Build balanced, output-independent partitions for every group product."""
    table = np.asarray(table, dtype=np.int64)
    n = len(table)
    if len(split_counts) != len(PARTITION_NAMES) or sum(split_counts) != n:
        raise ValueError("split counts must provide one complete group-sized partition")

    factorizations = {name: [] for name in PARTITION_NAMES}
    for product in range(n):
        pairs = [(left, right) for left in range(n) for right in range(n)
                 if table[left, right] == product]
        if len(pairs) != n:
            raise AssertionError(f"product {product} has {len(pairs)} factorizations")
        pairs.sort(key=lambda pair: _hash_bytes(
            namespace, "factorization", product, pair[0], pair[1]
        ))
        start = 0
        for name, count in zip(PARTITION_NAMES, split_counts):
            for slot, (left, right) in enumerate(pairs[start:start + count]):
                factorizations[name].append({
                    "left": left,
                    "right": right,
                    "product": product,
                    "slot": slot,
                })
            start += count

    elements = list(range(n))
    elements.sort(key=lambda element: _hash_bytes(namespace, "context", element))
    contexts = {}
    start = 0
    for name, count in zip(PARTITION_NAMES, split_counts):
        contexts[name] = elements[start:start + count]
        start += count

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    return {
        "schema_version": 1,
        "status": "frozen_before_activation_inspection",
        "namespace": namespace,
        "group": "A5",
        "group_size": n,
        "multiplication_convention": "(a*b)(i)=b(a(i))",
        "source_revision": _git_revision(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "group_table_sha256": hashlib.sha256(table.astype("<i8").tobytes()).hexdigest(),
        "partition_names": list(PARTITION_NAMES),
        "counts_per_product": dict(zip(PARTITION_NAMES, split_counts)),
        "factorizations": factorizations,
        "contexts": contexts,
        "summary": {
            name: {
                "factorizations": len(factorizations[name]),
                "contexts": len(contexts[name]),
            }
            for name in PARTITION_NAMES
        },
        "prospective_status": (
            "reserved is activation-held-out only; length-three behavior was already "
            "evaluated exhaustively and cannot support a prospective behavioral claim"
        ),
    }


def validate_partition_manifest(manifest, table):
    table = np.asarray(table, dtype=np.int64)
    n = len(table)
    seen = set()
    for name in PARTITION_NAMES:
        records = manifest["factorizations"][name]
        expected = manifest["counts_per_product"][name]
        counts = Counter(record["product"] for record in records)
        if counts != Counter({product: expected for product in range(n)}):
            raise ValueError(f"unbalanced factorization partition: {name}")
        for record in records:
            pair = (record["left"], record["right"])
            if pair in seen:
                raise ValueError(f"factorization leakage: {pair}")
            seen.add(pair)
            if table[pair] != record["product"]:
                raise ValueError(f"incorrect product record: {record}")
    if len(seen) != n * n:
        raise ValueError(f"partition covers {len(seen)} of {n * n} pairs")

    context_seen = set()
    for name in PARTITION_NAMES:
        values = manifest["contexts"][name]
        if context_seen.intersection(values):
            raise ValueError(f"context leakage in {name}")
        context_seen.update(values)
    if context_seen != set(range(n)):
        raise ValueError("context partitions do not cover the group")


def load_checkpoint_model(checkpoint_path):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") != 1 or "model_state" not in checkpoint:
        raise ValueError("expected a complete schema-version-1 checkpoint")
    config = checkpoint["config"]
    table, identity, elements, _ = get_group(config["group"])
    model = Transformer(
        len(table) + 1,
        len(table),
        d=config["d"],
        L=config["L"],
        H=config["H"],
        d_mlp=config["dmlp"],
        max_T=max(config["Ttest"], config["T"]) + 1,
        pos=config["pos"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint, table, identity, elements


def _batched_logits(model, inputs, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(np.asarray(inputs[start:start + batch_size], dtype=np.int64))
            outputs.append(run(model, batch).detach().cpu())
    return torch.cat(outputs).numpy()


def capture_vectors(model, inputs, hook_name, real_position, batch_size):
    vectors = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(np.asarray(inputs[start:start + batch_size], dtype=np.int64))
            hooks, cache = cache_hooks([hook_name])
            run(model, batch, hooks)
            vectors.append(cache[hook_name][:, real_position + 1].cpu())
    return torch.cat(vectors).numpy()


def patched_logits(model, inputs, source_vectors, hook_name, real_position, projector, batch_size):
    outputs = []
    projector = torch.as_tensor(projector, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch_inputs = torch.from_numpy(
                np.asarray(inputs[start:start + batch_size], dtype=np.int64)
            )
            source = torch.from_numpy(
                np.asarray(source_vectors[start:start + batch_size], dtype=np.float32)
            )

            def patch(residual, source=source):
                residual = residual.clone()
                index = real_position + 1
                delta = (source - residual[:, index]) @ projector
                residual[:, index] = residual[:, index] + delta
                return residual

            outputs.append(run(model, batch_inputs, {hook_name: patch}).cpu())
    return torch.cat(outputs).numpy()


def conjugacy_class_ids(table, identity):
    n = len(table)
    inverses = np.array([np.flatnonzero(table[g] == identity)[0] for g in range(n)])
    classes = []
    remaining = set(range(n))
    while remaining:
        element = min(remaining)
        conjugates = {int(table[table[h, element], inverses[h]]) for h in range(n)}
        classes.append(sorted(conjugates))
        remaining.difference_update(conjugates)
    class_id = np.empty(n, dtype=np.int64)
    for index, values in enumerate(classes):
        class_id[values] = index
    return class_id, classes


def candidate_targets(pairs, table, identity):
    pairs = np.asarray(pairs, dtype=np.int64)
    left, right = pairs[:, 0], pairs[:, 1]
    class_id, classes = conjugacy_class_ids(table, identity)
    product = table[left, right]
    return {
        "ordered_product": [product],
        "previous_token": [left],
        "local_token": [right],
        "reversed_product": [table[right, left]],
        "raw_pair": [left, right],
        "product_conjugacy_class": [class_id[product]],
        "nonalgebraic_pair_code": [(left + 17 * right) % len(table)],
    }, classes


def _one_hot(labels, classes):
    result = np.zeros((len(labels), classes), dtype=np.float64)
    result[np.arange(len(labels)), labels] = 1.0
    return result


def _fit_ridge_tasks(x, tasks, regularization):
    x = np.asarray(x, dtype=np.float64)
    x_mean = x.mean(axis=0)
    xc = x - x_mean
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        gram = xc.T @ xc + regularization * np.eye(x.shape[1])
    if not np.isfinite(gram).all():
        raise ValueError("nonfinite ridge-probe Gram matrix")
    fitted = []
    for labels in tasks:
        classes = int(np.max(labels)) + 1
        y = _one_hot(np.asarray(labels), classes)
        y_mean = y.mean(axis=0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rhs = xc.T @ (y - y_mean)
            weight = np.linalg.solve(gram, rhs)
        if not np.isfinite(weight).all():
            raise ValueError("nonfinite ridge-probe weight")
        fitted.append({"weight": weight, "mean": y_mean, "classes": classes})
    return x_mean, fitted


def _task_accuracy(x, tasks, x_mean, fitted, projector):
    x = np.asarray(x, dtype=np.float64) - x_mean
    scores = []
    for labels, task in zip(tasks, fitted):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            weight = projector @ task["weight"]
            logits = x @ weight + task["mean"]
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite ridge-probe logits")
        prediction = np.argmax(logits, axis=1)
        scores.append(float(np.mean(prediction == labels)))
    return float(np.mean(scores)), scores


def fit_candidate_projector(x_train, train_tasks, x_select, select_tasks, config):
    candidates = []
    fit_cache = {}
    for regularization in config["regularization_grid"]:
        x_mean, fitted = _fit_ridge_tasks(x_train, train_tasks, regularization)
        combined = np.concatenate([task["weight"] for task in fitted], axis=1)
        u, singular_values, _ = np.linalg.svd(combined, full_matrices=False)
        tolerance = singular_values[0] * max(combined.shape) * np.finfo(float).eps
        numerical_rank = int(np.sum(singular_values > tolerance))
        ranks = sorted(set(
            rank for rank in config["rank_grid"] + [numerical_rank]
            if 1 <= rank <= numerical_rank
        ))
        for rank in ranks:
            basis = u[:, :rank]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                projector = basis @ basis.T
            if not np.isfinite(projector).all():
                raise ValueError("nonfinite candidate projector")
            score, task_scores = _task_accuracy(
                x_select, select_tasks, x_mean, fitted, projector
            )
            candidates.append({
                "regularization": regularization,
                "rank": rank,
                "score": score,
                "task_scores": task_scores,
                "numerical_rank": numerical_rank,
            })
        fit_cache[regularization] = (x_mean, fitted, u, singular_values, numerical_rank)

    if not candidates:
        raise ValueError("candidate probe has zero numerical rank")
    selected = sorted(
        candidates,
        key=lambda item: (-item["score"], item["rank"], -item["regularization"]),
    )[0]
    x_mean, fitted, u, singular_values, numerical_rank = fit_cache[
        selected["regularization"]
    ]
    basis = u[:, :selected["rank"]]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        projector = basis @ basis.T
    if not np.isfinite(projector).all():
        raise ValueError("nonfinite selected projector")
    return {
        "projector": projector,
        "x_mean": x_mean,
        "fitted": fitted,
        "selected": selected,
        "selection_curve": candidates,
        "singular_values": singular_values,
        "numerical_rank": numerical_rank,
    }


def _records_by_product(manifest, partition):
    grouped = {product: [] for product in range(manifest["group_size"])}
    for record in manifest["factorizations"][partition]:
        grouped[record["product"]].append(record)
    for records in grouped.values():
        records.sort(key=lambda record: record["slot"])
    return grouped


def build_interventions(manifest, table):
    """Build fixed causal source/base pairs without crossing data partitions."""
    n = len(table)
    partition = "causal_evaluation"
    grouped = _records_by_product(manifest, partition)
    contexts = manifest["contexts"][partition]
    main = []
    for base_product in range(n):
        for source_product in range(n):
            if base_product == source_product:
                continue
            digest = _hash_int(
                manifest["namespace"], "main", base_product, source_product
            )
            base_record = grouped[base_product][digest % len(grouped[base_product])]
            source_record = grouped[source_product][
                (digest // 11) % len(grouped[source_product])
            ]
            context = contexts[(digest // 101) % len(contexts)]
            source_context = contexts[(digest // 1009) % len(contexts)]
            base = [base_record["left"], base_record["right"], context]
            source = [source_record["left"], source_record["right"], source_context]
            record_id = f"zb{base_product:02d}-zs{source_product:02d}"
            main.append({
                "id": record_id,
                "batch": _hash_int(manifest["namespace"], "batch", record_id) % 2,
                "base": base,
                "source": source,
                "base_product": base_product,
                "source_product": source_product,
                "symbolic_base": [base[0], base_product, int(table[base_product, context])],
                "expected": [base[0], source_product, int(table[source_product, context])],
            })

    same_product = []
    for product in range(n):
        records = grouped[product]
        for slot, base_record in enumerate(records):
            shift = 1 + _hash_int(manifest["namespace"], "same", product, slot) % (len(records) - 1)
            source_record = records[(slot + shift) % len(records)]
            context = contexts[slot % len(contexts)]
            source_context = contexts[(slot + 1) % len(contexts)]
            base = [base_record["left"], base_record["right"], context]
            source = [source_record["left"], source_record["right"], source_context]
            same_product.append({
                "id": f"same-z{product:02d}-s{slot:02d}",
                "base": base,
                "source": source,
                "product": product,
                "symbolic_base": [base[0], product, int(table[product, context])],
            })
    return main, same_product


def _as_arrays(records):
    return {
        key: np.asarray([record[key] for record in records], dtype=np.int64)
        for key in ("base", "source", "symbolic_base")
    } | {
        "expected": np.asarray([record["expected"] for record in records], dtype=np.int64),
        "batch": np.asarray([record["batch"] for record in records], dtype=np.int64),
        "source_product": np.asarray(
            [record["source_product"] for record in records], dtype=np.int64
        ),
        "ids": [record["id"] for record in records],
    }


def _bootstrap_interval(correct, seed, draws):
    correct = np.asarray(correct, dtype=np.float64)
    if len(correct) == 0 or draws == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 200):
        count = min(200, draws - start)
        indices = rng.integers(0, len(correct), size=(count, len(correct)))
        values[start:start + count] = correct[indices].mean(axis=1)
    return np.quantile(values, [0.025, 0.975]).tolist()


def _margin(logits, expected):
    expected_scores = logits[np.arange(len(logits)), expected]
    masked = logits.copy()
    masked[np.arange(len(logits)), expected] = -np.inf
    return expected_scores - masked.max(axis=1)


def summarize_counterfactual(
    patched_logits,
    clean_logits,
    expected,
    symbolic_base,
    table,
    mask,
    batch_labels,
    bootstrap_seed,
    bootstrap_draws,
):
    predictions = patched_logits.argmax(axis=-1)
    clean_predictions = clean_logits.argmax(axis=-1)
    identity = int(np.flatnonzero(
        np.all(table == np.arange(len(table))[None, :], axis=1)
    )[0])
    inverses = np.array([
        np.flatnonzero(table[g] == identity)[0] for g in range(len(table))
    ])

    def summarize_subset(subset, conditioning_mask, seed_offset):
        indices = np.flatnonzero(conditioning_mask & subset)
        if len(indices) == 0:
            return {"n": 0}
        pred = predictions[indices]
        exp = expected[indices]
        clean = clean_predictions[indices]
        patched = patched_logits[indices]
        clean_log = clean_logits[indices]
        exact = pred == exp
        actual_changed = pred != clean
        expected_changed = exp != symbolic_base[indices]
        actual_sets = [tuple(np.flatnonzero(row).tolist()) for row in actual_changed]
        expected_sets = [tuple(np.flatnonzero(row).tolist()) for row in expected_changed]
        changed_counts = Counter(str(value) for value in actual_sets)
        wrong = {}
        for position in (1, 2):
            incorrect = ~exact[:, position]
            deltas = table[inverses[exp[incorrect, position]], pred[incorrect, position]]
            wrong[str(position)] = {
                "count": int(incorrect.sum()),
                "error_elements": [
                    {"element": int(element), "count": int(count)}
                    for element, count in Counter(deltas.tolist()).most_common(10)
                ],
            }
        logit_effects = []
        for position in range(3):
            target = exp[:, position]
            base_target = symbolic_base[indices, position]
            rows = np.arange(len(indices))
            expected_delta = patched[rows, position, target] - clean_log[rows, position, target]
            base_delta = patched[rows, position, base_target] - clean_log[rows, position, base_target]
            patched_margin = _margin(patched[:, position], target)
            clean_margin = _margin(clean_log[:, position], target)
            logit_effects.append({
                "mean_expected_class_delta": float(expected_delta.mean()),
                "mean_base_class_delta": float(base_delta.mean()),
                "mean_expected_margin": float(patched_margin.mean()),
                "mean_expected_margin_change": float((patched_margin - clean_margin).mean()),
            })
        return {
            "n": len(indices),
            "exact_by_position": exact.mean(axis=0).tolist(),
            "position_1_iia_ci95": _bootstrap_interval(
                exact[:, 1], bootstrap_seed + seed_offset + 1, bootstrap_draws
            ),
            "position_2_iia_ci95": _bootstrap_interval(
                exact[:, 2], bootstrap_seed + seed_offset + 2, bootstrap_draws
            ),
            "sequence_exact": float(exact.all(axis=1).mean()),
            "position_0_specificity": float((pred[:, 0] == clean[:, 0]).mean()),
            "effect_set_exact": float(np.mean([
                actual == wanted for actual, wanted in zip(actual_sets, expected_sets)
            ])),
            "actual_changed_sets": dict(sorted(changed_counts.items())),
            "wrong_outputs": wrong,
            "logit_effects": logit_effects,
        }

    all_subset = np.ones(len(mask), dtype=bool)
    result = {
        "all_eligible": summarize_subset(all_subset, np.ones(len(mask), dtype=bool), 0),
        "competence_conditioned": summarize_subset(all_subset, mask, 100),
        "fixed_batches": {},
    }
    for batch in (0, 1):
        batch_subset = batch_labels == batch
        result["fixed_batches"][str(batch)] = {
            "all_eligible": summarize_subset(
                batch_subset, np.ones(len(mask), dtype=bool), 200 + 20 * batch
            ),
            "competence_conditioned": summarize_subset(
                batch_subset, mask, 210 + 20 * batch
            ),
        }
    return result


def summarize_specificity(patched_logits, clean_logits):
    prediction_same = patched_logits.argmax(axis=-1) == clean_logits.argmax(axis=-1)
    return {
        "n": len(patched_logits),
        "prediction_unchanged_by_position": prediction_same.mean(axis=0).tolist(),
        "sequence_prediction_unchanged": float(prediction_same.all(axis=1).mean()),
        "max_abs_logit_difference": float(np.max(np.abs(patched_logits - clean_logits))),
    }


def _partition_pairs(manifest, partition):
    records = manifest["factorizations"][partition]
    pairs = np.asarray([[record["left"], record["right"]] for record in records], dtype=np.int64)
    products = np.asarray([record["product"] for record in records], dtype=np.int64)
    return pairs, products


def _candidate_report(fit, width):
    selected = fit["selected"]
    return {
        "selected_regularization": selected["regularization"],
        "selected_rank": selected["rank"],
        "rank_fraction_of_width": selected["rank"] / width,
        "near_full_rank": selected["rank"] >= int(0.75 * width),
        "selection_score": selected["score"],
        "selection_task_scores": selected["task_scores"],
        "numerical_rank": fit["numerical_rank"],
        "selection_curve": fit["selection_curve"],
        "singular_values": fit["singular_values"].tolist(),
    }


def _random_projector(width, rank, rng):
    basis, _ = np.linalg.qr(rng.normal(size=(width, rank)))
    return basis @ basis.T


def fit_alignments(config, manifest):
    checkpoint_path = Path(config["checkpoint"])
    if sha256_file(checkpoint_path) != config["checkpoint_sha256"]:
        raise ValueError("checkpoint hash does not match frozen config")
    partition_path = Path(config["partition_manifest"])
    if sha256_file(partition_path) != config["partition_manifest_sha256"]:
        raise ValueError("partition manifest hash does not match frozen config")

    torch.set_num_threads(1)
    model, checkpoint, table, identity, _ = load_checkpoint_model(checkpoint_path)
    validate_partition_manifest(manifest, table)
    width = checkpoint["config"]["d"]
    batch_size = config["batch_size"]

    partition_data = {}
    for partition in ("discovery", "alignment_selection"):
        pairs, _ = _partition_pairs(manifest, partition)
        vectors = capture_vectors(model, pairs, "resid_pre1", 1, batch_size)
        targets, classes = candidate_targets(pairs, table, identity)
        partition_data[partition] = {"pairs": pairs, "vectors": vectors, "targets": targets}

    fits = {}
    probe_reports = {}
    for name in partition_data["discovery"]["targets"]:
        fit = fit_candidate_projector(
            partition_data["discovery"]["vectors"],
            partition_data["discovery"]["targets"][name],
            partition_data["alignment_selection"]["vectors"],
            partition_data["alignment_selection"]["targets"][name],
            config["probe"],
        )
        fits[name] = fit
        probe_reports[name] = _candidate_report(fit, width)

    report = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "status": "frozen_before_causal_evaluation",
        "checkpoint_sha256": config["checkpoint_sha256"],
        "partition_manifest_sha256": config["partition_manifest_sha256"],
        "source_revision": _git_revision(),
        "probe_reports": probe_reports,
        "conjugacy_classes": classes,
        "data_used": ["discovery", "alignment_selection"],
        "data_not_read": ["causal_evaluation", "reserved"],
    }
    return fits, report


def run_experiment(config, manifest):
    checkpoint_path = Path(config["checkpoint"])
    if sha256_file(checkpoint_path) != config["checkpoint_sha256"]:
        raise ValueError("checkpoint hash does not match frozen config")
    partition_path = Path(config["partition_manifest"])
    if sha256_file(partition_path) != config["partition_manifest_sha256"]:
        raise ValueError("partition manifest hash does not match frozen config")
    alignment_path = Path(config["alignment_artifact"])
    if sha256_file(alignment_path) != config["alignment_artifact_sha256"]:
        raise ValueError("alignment artifact hash does not match frozen config")
    alignment_report_path = Path(config["alignment_report"])
    if sha256_file(alignment_report_path) != config["alignment_report_sha256"]:
        raise ValueError("alignment report hash does not match frozen config")

    fits, recomputed_report = fit_alignments(config, manifest)
    frozen = np.load(alignment_path)
    for name, fit in fits.items():
        np.testing.assert_allclose(
            fit["projector"], frozen[f"{name}_projector"], rtol=0, atol=1e-12
        )
    recorded_report = json.loads(alignment_report_path.read_text())
    if recorded_report["probe_reports"] != recomputed_report["probe_reports"]:
        raise ValueError("recomputed alignment report differs from frozen report")

    torch.set_num_threads(1)
    model, checkpoint, table, identity, _ = load_checkpoint_model(checkpoint_path)
    width = checkpoint["config"]["d"]
    batch_size = config["batch_size"]
    causal_pairs, _ = _partition_pairs(manifest, "causal_evaluation")
    causal_vectors = capture_vectors(model, causal_pairs, "resid_pre1", 1, batch_size)
    causal_targets, classes = candidate_targets(causal_pairs, table, identity)
    probe_reports = dict(recorded_report["probe_reports"])
    for name, fit in fits.items():
        causal_score, causal_tasks = _task_accuracy(
            causal_vectors,
            causal_targets[name],
            fit["x_mean"],
            fit["fitted"],
            fit["projector"],
        )
        probe_reports[name] = probe_reports[name] | {
            "causal_partition_probe_score": causal_score,
            "causal_partition_task_scores": causal_tasks,
        }

    result = _causal_evaluation(
        config,
        manifest,
        model,
        checkpoint,
        table,
        identity,
        fits,
        probe_reports,
        classes,
    )
    result["interpretation"] = classify_hypotheses(result, config)
    return result


def _causal_evaluation(
    config,
    manifest,
    model,
    checkpoint,
    table,
    identity,
    fits,
    probe_reports,
    classes,
):
    width = checkpoint["config"]["d"]
    batch_size = config["batch_size"]

    main_records, same_records = build_interventions(manifest, table)
    main = _as_arrays(main_records)
    base_logits = _batched_logits(model, main["base"], batch_size)
    source_logits = _batched_logits(model, main["source"], batch_size)
    base_predictions = base_logits.argmax(axis=-1)
    source_predictions = source_logits.argmax(axis=-1)
    competence = (
        (base_predictions == main["symbolic_base"]).all(axis=1)
        & (source_predictions[:, 1] == main["source_product"])
    )
    source_vectors = capture_vectors(model, main["source"], "resid_pre1", 1, batch_size)

    causal_results = {}
    projectors = {name: fit["projector"] for name, fit in fits.items()}
    projectors["whole_residual_diagnostic"] = np.eye(width)
    projectors["ordered_product_orthogonal_complement"] = (
        np.eye(width) - fits["ordered_product"]["projector"]
    )
    for index, (name, projector) in enumerate(projectors.items()):
        logits = patched_logits(
            model, main["base"], source_vectors, "resid_pre1", 1, projector, batch_size
        )
        causal_results[name] = summarize_counterfactual(
            logits,
            base_logits,
            main["expected"],
            main["symbolic_base"],
            table,
            competence.copy(),
            main["batch"],
            config["bootstrap_seed"] + 1000 * index,
            config["bootstrap_draws"] if name == "ordered_product" else 0,
        )

    product_projector = fits["ordered_product"]["projector"]
    product_rank = fits["ordered_product"]["selected"]["rank"]
    random_results = []
    rng = np.random.default_rng(config["control_seed"])
    for draw in range(config["random_subspace_draws"]):
        projector = _random_projector(width, product_rank, rng)
        logits = patched_logits(
            model, main["base"], source_vectors, "resid_pre1", 1, projector, batch_size
        )
        summary = summarize_counterfactual(
            logits,
            base_logits,
            main["expected"],
            main["symbolic_base"],
            table,
            competence.copy(),
            main["batch"],
            config["bootstrap_seed"] + 100_000 + draw * 1000,
            0,
        )
        random_results.append(summary)

    by_source_product = {product: [] for product in range(len(table))}
    for index, product in enumerate(main["source_product"]):
        by_source_product[int(product)].append(index)
    shuffled_vectors = np.empty_like(source_vectors)
    for index, product in enumerate(main["source_product"]):
        wrong_product = (int(product) + 1) % len(table)
        choices = by_source_product[wrong_product]
        choice = choices[_hash_int(manifest["namespace"], "shuffle", index) % len(choices)]
        shuffled_vectors[index] = source_vectors[choice]
    shuffled_logits = patched_logits(
        model, main["base"], shuffled_vectors, "resid_pre1", 1,
        product_projector, batch_size
    )
    shuffled_result = summarize_counterfactual(
        shuffled_logits,
        base_logits,
        main["expected"],
        main["symbolic_base"],
        table,
        competence.copy(),
        main["batch"],
        config["bootstrap_seed"] + 200_000,
        0,
    )

    same_base = np.asarray([record["base"] for record in same_records], dtype=np.int64)
    same_source = np.asarray([record["source"] for record in same_records], dtype=np.int64)
    same_base_logits = _batched_logits(model, same_base, batch_size)
    same_source_vectors = capture_vectors(model, same_source, "resid_pre1", 1, batch_size)
    same_logits = patched_logits(
        model, same_base, same_source_vectors, "resid_pre1", 1,
        product_projector, batch_size
    )
    same_specificity = summarize_specificity(same_logits, same_base_logits)

    noop_source_vectors = capture_vectors(model, same_base, "resid_pre1", 1, batch_size)
    noop_logits = patched_logits(
        model, same_base, noop_source_vectors, "resid_pre1", 1,
        product_projector, batch_size
    )
    noop_specificity = summarize_specificity(noop_logits, same_base_logits)

    wrong_sites = {}
    for site_index, (hook_name, real_position) in enumerate([
        ("resid_pre1", 0),
        ("resid_pre1", 2),
        ("resid_pre0", 1),
        ("resid_final", 1),
    ]):
        vectors = capture_vectors(model, main["source"], hook_name, real_position, batch_size)
        logits = patched_logits(
            model, main["base"], vectors, hook_name, real_position,
            product_projector, batch_size
        )
        key = f"{hook_name}@real_position_{real_position}"
        wrong_sites[key] = summarize_counterfactual(
            logits,
            base_logits,
            main["expected"],
            main["symbolic_base"],
            table,
            competence.copy(),
            main["batch"],
            config["bootstrap_seed"] + 300_000 + site_index * 1000,
            0,
        )

    random_position_1 = [
        result["all_eligible"]["exact_by_position"][1] for result in random_results
    ]
    random_position_2 = [
        result["all_eligible"]["exact_by_position"][2] for result in random_results
    ]
    controls = {
        "matched_rank_random_subspaces": {
            "rank": product_rank,
            "draws": len(random_results),
            "position_1_iia_mean": float(np.mean(random_position_1)),
            "position_1_iia_max": float(np.max(random_position_1)),
            "position_2_iia_mean": float(np.mean(random_position_2)),
            "position_2_iia_max": float(np.max(random_position_2)),
            "results": random_results,
        },
        "shuffled_source_alignment": shuffled_result,
        "same_product_specificity": same_specificity,
        "base_to_base_noop_specificity": noop_specificity,
        "wrong_sites": wrong_sites,
    }

    result = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "status": "completed_without_causal_tuning",
        "source_revision": _git_revision(),
        "checkpoint_sha256": config["checkpoint_sha256"],
        "partition_manifest_sha256": config["partition_manifest_sha256"],
        "hypotheses": {
            "H_state_representation": "resid_pre1@1 linearly encodes z=x0*x1",
            "H_state_causal": "a selective z patch sets output position 1 to z_source",
            "H_route": "the same patch sets output position 2 to z_source*x2_base",
        },
        "conditioning_rule": config["conditioning_rule"],
        "intervention_counts": {
            "changed_product": len(main_records),
            "same_product": len(same_records),
            "competence_conditioned": int(competence.sum()),
            "fixed_batches": Counter(main["batch"].tolist()),
        },
        "probe_reports": probe_reports,
        "conjugacy_classes": classes,
        "causal_results": causal_results,
        "controls": controls,
        "interpretation_note": (
            "Whole-residual patching is diagnostic only. Failure of a tested linear "
            "projector does not exclude nonlinear, distributed, or other group representations."
        ),
    }
    return result


def classify_hypotheses(result, config):
    thresholds = config["strong_support_thresholds"]
    product = result["causal_results"]["ordered_product"]
    primary = product["all_eligible"]
    controls = result["controls"]
    random_control = controls["matched_rank_random_subspaces"]
    shuffled = controls["shuffled_source_alignment"]["all_eligible"]
    wrong_sites = controls["wrong_sites"]
    same_specificity = controls["same_product_specificity"][
        "sequence_prediction_unchanged"
    ]
    noop_specificity = controls["base_to_base_noop_specificity"][
        "sequence_prediction_unchanged"
    ]

    def control_max(position):
        values = [
            random_control[f"position_{position}_iia_max"],
            shuffled["exact_by_position"][position],
        ]
        values.extend(
            summary["all_eligible"]["exact_by_position"][position]
            for summary in wrong_sites.values()
        )
        return max(values)

    def batches_pass(position):
        return all(
            summary["all_eligible"]["exact_by_position"][position]
            >= thresholds["position_iia"]
            for summary in product["fixed_batches"].values()
        )

    probe_score = result["probe_reports"]["ordered_product"][
        "causal_partition_probe_score"
    ]
    state_iia = primary["exact_by_position"][1]
    route_iia = primary["exact_by_position"][2]
    state_control = control_max(1)
    route_control = control_max(2)
    state_gap = state_iia - state_control
    route_gap = route_iia - route_control
    common = (
        same_specificity >= thresholds["same_product_specificity"]
        and noop_specificity >= thresholds["noop_specificity"]
    )
    state_strong = (
        state_iia >= thresholds["position_iia"]
        and state_gap >= thresholds["matched_control_gap"]
        and common
        and batches_pass(1)
    )
    route_strong = (
        state_strong
        and route_iia >= thresholds["position_iia"]
        and route_gap >= thresholds["matched_control_gap"]
        and batches_pass(2)
    )

    if probe_score >= thresholds["position_iia"]:
        representation = "strong_support"
    elif probe_score > 1 / 60:
        representation = "partial_support"
    else:
        representation = "no_demonstrated_linear_alignment"
    if state_strong:
        state = "strong_support"
    elif state_iia > state_control:
        state = "partial_support"
    else:
        state = "no_demonstrated_alignment"
    route_upper = primary["position_2_iia_ci95"][1]
    if route_strong:
        route = "strong_support"
    elif state_strong and route_upper is not None and route_upper < thresholds["position_iia"]:
        route = "specific_program_dependency_falsified"
    elif route_iia > route_control:
        route = "partial_support"
    else:
        route = "no_demonstrated_dependency"
    return {
        "H_state_representation": representation,
        "H_state_causal_position_1": state,
        "H_route_position_2": route,
        "diagnostics": {
            "position_1_iia": state_iia,
            "position_1_control_max": state_control,
            "position_1_gap": state_gap,
            "position_2_iia": route_iia,
            "position_2_control_max": route_control,
            "position_2_gap": route_gap,
            "same_product_specificity": same_specificity,
            "noop_specificity": noop_specificity,
        },
        "scope": (
            "These decisions apply to the frozen linear alignment and registered "
            "dependency only; they do not exclude other group representations."
        ),
    }


def behavioral_diagnostics(checkpoint_path, batch_size):
    model, checkpoint, table, identity, _ = load_checkpoint_model(checkpoint_path)
    n = len(table)
    inverses = np.array([np.flatnonzero(table[g] == identity)[0] for g in range(n)])
    errors = []
    total = n ** 3
    domain = itertools.product(range(n), repeat=3)
    batch = []
    with torch.no_grad():
        for values in domain:
            batch.append(values)
            if len(batch) < batch_size:
                continue
            errors.extend(_diagnose_batch(model, np.asarray(batch), table, identity, inverses))
            batch = []
        if batch:
            errors.extend(_diagnose_batch(model, np.asarray(batch), table, identity, inverses))

    eval_rng = np.random.default_rng(checkpoint["config"]["eval_seed"])
    sampled_inputs = np.concatenate([
        eval_rng.integers(0, n, size=(checkpoint["config"]["eval_batch_size"], checkpoint["config"]["Ttest"]))
        for _ in range(checkpoint["config"]["eval_batches"])
    ])
    logits = _batched_logits(model, sampled_inputs, batch_size)
    predictions = logits.argmax(axis=-1)
    targets = prefix_products(sampled_inputs, table, identity)
    trailing_four = np.full(len(sampled_inputs), identity, dtype=np.int64)
    for position in range(1, 5):
        trailing_four = table[trailing_four, sampled_inputs[:, position]]
    position = 4
    position_four = {
        "samples": len(sampled_inputs),
        "model_accuracy": float(np.mean(predictions[:, position] == targets[:, position])),
        "trailing_four_target_accuracy": float(np.mean(trailing_four == targets[:, position])),
        "model_trailing_four_agreement": float(np.mean(predictions[:, position] == trailing_four)),
        "accuracy_when_x0_identity": float(np.mean(
            predictions[sampled_inputs[:, 0] == identity, position]
            == targets[sampled_inputs[:, 0] == identity, position]
        )),
        "accuracy_when_x0_nonidentity": float(np.mean(
            predictions[sampled_inputs[:, 0] != identity, position]
            == targets[sampled_inputs[:, 0] != identity, position]
        )),
    }
    return {
        "schema_version": 1,
        "status": "retrospective_not_prospective",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "length_three": {
            "sequences": total,
            "errors": len(errors),
            "all_errors": errors,
            "all_correct_target_rank_two": all(error["target_rank"] == 2 for error in errors),
            "mean_target_margin": float(np.mean([error["target_margin"] for error in errors])),
            "median_target_margin": float(np.median([error["target_margin"] for error in errors])),
            "error_element_counts": dict(sorted(Counter(
                error["error_element"] for error in errors
            ).items())),
            "middle_identity_errors": sum(error["input"][1] == identity for error in errors),
        },
        "sampled_position_four": position_four,
    }


def _diagnose_batch(model, inputs, table, identity, inverses):
    targets = prefix_products(inputs, table, identity)
    logits = run(model, torch.from_numpy(inputs)).cpu().numpy()
    predictions = logits.argmax(axis=-1)
    rows = np.flatnonzero(predictions[:, 2] != targets[:, 2])
    errors = []
    for row in rows:
        target = int(targets[row, 2])
        prediction = int(predictions[row, 2])
        order = np.argsort(-logits[row, 2])
        target_rank = int(np.flatnonzero(order == target)[0]) + 1
        other = np.max(np.delete(logits[row, 2], target))
        errors.append({
            "input": inputs[row].tolist(),
            "target": target,
            "prediction": prediction,
            "target_rank": target_rank,
            "target_margin": float(logits[row, 2, target] - other),
            "error_element": int(table[inverses[target], prediction]),
        })
    return errors


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze-partitions")
    freeze.add_argument("--checkpoint", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--namespace", required=True)

    diagnose = subparsers.add_parser("diagnose")
    diagnose.add_argument("--checkpoint", type=Path, required=True)
    diagnose.add_argument("--output", type=Path, required=True)
    diagnose.add_argument("--batch-size", type=int, default=1024)

    fit = subparsers.add_parser("fit-alignments")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--alignments-output", type=Path, required=True)

    execute = subparsers.add_parser("run")
    execute.add_argument("--config", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    table, _, _, _ = get_group("A5")
    if args.command == "freeze-partitions":
        manifest = build_partition_manifest(table, args.checkpoint, args.namespace)
        validate_partition_manifest(manifest, table)
        _atomic_json_dump(manifest, args.output)
        print(json.dumps({
            "output": str(args.output),
            "sha256": sha256_file(args.output),
            "summary": manifest["summary"],
        }, indent=2, sort_keys=True))
    elif args.command == "diagnose":
        result = behavioral_diagnostics(args.checkpoint, args.batch_size)
        _atomic_json_dump(result, args.output)
        print(json.dumps({
            "output": str(args.output),
            "sha256": sha256_file(args.output),
            "errors": result["length_three"]["errors"],
            "position_four": result["sampled_position_four"],
        }, indent=2, sort_keys=True))
    elif args.command == "fit-alignments":
        config = json.loads(args.config.read_text())
        manifest = json.loads(Path(config["partition_manifest"]).read_text())
        fits, report = fit_alignments(config, manifest)
        _atomic_json_dump(report, args.output)
        args.alignments_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.alignments_output,
            **{f"{name}_projector": fit["projector"] for name, fit in fits.items()},
        )
        print(json.dumps({
            "output": str(args.output),
            "sha256": sha256_file(args.output),
            "alignments": str(args.alignments_output),
            "alignments_sha256": sha256_file(args.alignments_output),
            "product_probe": report["probe_reports"]["ordered_product"],
        }, indent=2, sort_keys=True))
    else:
        config = json.loads(args.config.read_text())
        if sha256_file(config["analysis_source"]) != config["analysis_source_sha256"]:
            raise ValueError("analysis source hash does not match frozen config")
        manifest = json.loads(Path(config["partition_manifest"]).read_text())
        result = run_experiment(config, manifest)
        _atomic_json_dump(result, args.output)
        print(json.dumps({
            "output": str(args.output),
            "sha256": sha256_file(args.output),
            "interpretation": result["interpretation"],
            "product_probe": result["probe_reports"]["ordered_product"],
            "product_causal": result["causal_results"]["ordered_product"],
        }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
