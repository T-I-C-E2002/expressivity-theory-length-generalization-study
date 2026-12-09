"""Exhaustive RASP-to-Tracr calibration with semantic interventions."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import jax
import numpy as np
from tracr.compiler import compiling
from tracr.compiler import lib
from tracr.compiler import nodes
from tracr.compiler import rasp_to_graph
from tracr.rasp import rasp


Oracle = Callable[[Sequence[int]], list[Any]]


@dataclass(frozen=True)
class ProgramSpec:
    name: str
    program: rasp.SOp
    causal: bool
    intervention_variable: str
    output_variable: str
    output_kind: str
    oracle: Oracle
    intervened_oracle: Callable[[Sequence[int], Sequence[int], int], list[Any]]


@dataclass(frozen=True)
class Patch:
    site: int
    position: int
    dimensions: tuple[int, ...]
    values: np.ndarray


def _mirror_oracle(xs: Sequence[int]) -> list[bool]:
    return [token == xs[len(xs) - 1 - position] for position, token in enumerate(xs)]


def _mirror_intervened(
    base: Sequence[int], source: Sequence[int], position: int
) -> list[bool]:
    out = _mirror_oracle(base)
    out[position] = base[position] == source[len(source) - 1 - position]
    return out


def _prefix_fraction_oracle(xs: Sequence[int]) -> list[float]:
    total = 0
    out = []
    for position, token in enumerate(xs):
        total += int(token == 1)
        out.append(total / (position + 1))
    return out


def _prefix_fraction_intervened(
    base: Sequence[int], source: Sequence[int], position: int
) -> list[float]:
    changed = list(base)
    changed[position] = source[position]
    return _prefix_fraction_oracle(changed)


def build_programs() -> dict[str, ProgramSpec]:
    reverse = lib.make_reverse(rasp.tokens).named("reverse")
    mirror_equal = rasp.SequenceMap(
        lambda token, mirror: token == mirror,
        rasp.tokens,
        reverse,
    ).named("mirror_equal")

    is_one = rasp.numerical(rasp.tokens == 1).named("is_one")
    prefix_one_fraction = lib.make_frac_prevs(is_one).named("prefix_one_fraction")

    return {
        "mirror_equal": ProgramSpec(
            name="mirror_equal",
            program=mirror_equal,
            causal=False,
            intervention_variable="reverse",
            output_variable="mirror_equal",
            output_kind="categorical",
            oracle=_mirror_oracle,
            intervened_oracle=_mirror_intervened,
        ),
        "prefix_one_fraction": ProgramSpec(
            name="prefix_one_fraction",
            program=prefix_one_fraction,
            causal=True,
            intervention_variable="is_one",
            output_variable="prefix_one_fraction",
            output_kind="numerical",
            oracle=_prefix_fraction_oracle,
            intervened_oracle=_prefix_fraction_intervened,
        ),
    }


def enumerate_domain(vocab: Sequence[int], lengths: Sequence[int]) -> list[tuple[int, ...]]:
    return [
        sequence
        for length in lengths
        for sequence in itertools.product(vocab, repeat=length)
    ]


def _affine(x: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    out = x @ np.asarray(params["w"])
    if "b" in params:
        out = out + np.asarray(params["b"])
    return out


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _apply_patch(residual: np.ndarray, patch: Patch | None, site: int) -> np.ndarray:
    if patch is None or patch.site != site:
        return residual
    out = residual.copy()
    out[0, patch.position, list(patch.dimensions)] = patch.values
    return out


def forward_from_embeddings(
    embeddings: np.ndarray,
    params: dict[str, Any],
    config: Any,
    patch: Patch | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Reproduce Tracr's no-LayerNorm transformer and optionally patch a site."""
    if config.layer_norm:
        raise ValueError("calibration forward assumes Tracr layer_norm=False")
    if config.dropout_rate:
        raise ValueError("calibration forward assumes dropout_rate=0")

    residual = np.asarray(embeddings).copy()
    half_layer_residuals = []
    batch, length, model_width = residual.shape

    for layer in range(config.num_layers):
        prefix = f"transformer/layer_{layer}/attn"
        query = _affine(residual, params[f"{prefix}/query"])
        key = _affine(residual, params[f"{prefix}/key"])
        value = _affine(residual, params[f"{prefix}/value"])

        query = query.reshape(batch, length, config.num_heads, config.key_size)
        key = key.reshape(batch, length, config.num_heads, config.key_size)
        value = value.reshape(batch, length, config.num_heads, config.key_size)
        logits = np.einsum("bthd,bThd->bhtT", query, key)
        logits = logits / np.asarray(math.sqrt(config.key_size), dtype=logits.dtype)
        if config.causal:
            causal_mask = np.tril(np.ones((1, 1, length, length), dtype=bool))
            logits = np.where(causal_mask, logits, np.asarray(-1e30, logits.dtype))
        weights = _softmax(logits)
        attended = np.einsum("bhtT,bThd->bthd", weights, value)
        attended = attended.reshape(batch, length, -1)
        attention_output = _affine(attended, params[f"{prefix}/linear"])
        residual = residual + attention_output
        residual = _apply_patch(residual, patch, site=2 * layer)
        half_layer_residuals.append(residual.copy())

        mlp_prefix = f"transformer/layer_{layer}/mlp"
        hidden = _affine(residual, params[f"{mlp_prefix}/linear_1"])
        hidden = np.asarray(config.activation_function(hidden))
        mlp_output = _affine(hidden, params[f"{mlp_prefix}/linear_2"])
        residual = residual + mlp_output
        residual = _apply_patch(residual, patch, site=2 * layer + 1)
        half_layer_residuals.append(residual.copy())

    return residual, half_layer_residuals


def _label_stem(label: str) -> str:
    return label.split(":", 1)[0]


def find_label_dimensions(labels: Sequence[str], requested_name: str) -> tuple[int, ...]:
    stems = {
        _label_stem(label)
        for label in labels
        if _label_stem(label) == requested_name
        or _label_stem(label).startswith(f"{requested_name}_")
    }
    if len(stems) != 1:
        raise ValueError(
            f"expected one residual stem for {requested_name!r}, found {sorted(stems)}"
        )
    stem = next(iter(stems))
    return tuple(i for i, label in enumerate(labels) if _label_stem(label) == stem)


def decode_residual(
    residual: np.ndarray,
    labels: Sequence[str],
    output_dimensions: Sequence[int],
    output_kind: str,
) -> list[Any]:
    scores = residual[0, 1:][:, list(output_dimensions)]
    if output_kind == "numerical":
        if scores.ndim == 1:
            return scores.astype(float).tolist()
        if scores.shape[1] != 1:
            raise ValueError("numerical output must occupy one residual dimension")
        return scores[:, 0].astype(float).tolist()

    values = [ast.literal_eval(labels[index].split(":", 1)[1]) for index in output_dimensions]
    choices = np.argmax(scores, axis=-1)
    return [values[index] for index in choices]


def _equal(actual: Sequence[Any], expected: Sequence[Any], tolerance: float) -> bool:
    if len(actual) != len(expected):
        return False
    return all(
        abs(float(left) - float(right)) <= tolerance
        if isinstance(left, (float, np.floating)) or isinstance(right, float)
        else left == right
        for left, right in zip(actual, expected)
    )


def _max_abs_error(actual: Sequence[Any], expected: Sequence[Any]) -> float:
    if not actual:
        return 0.0
    return max(abs(float(left) - float(right)) for left, right in zip(actual, expected))


def _parameter_hash(params: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for module_name in sorted(params):
        digest.update(module_name.encode())
        for parameter_name in sorted(params[module_name]):
            digest.update(parameter_name.encode())
            array = np.ascontiguousarray(np.asarray(params[module_name][parameter_name]))
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _parameter_stats(params: dict[str, Any]) -> dict[str, Any]:
    arrays = [
        np.asarray(array)
        for module in params.values()
        for array in module.values()
    ]
    return {
        "all_finite": all(bool(np.isfinite(array).all()) for array in arrays),
        "max_abs": max(float(np.max(np.abs(array))) for array in arrays),
        "scalar_count": sum(int(array.size) for array in arrays),
    }


def _validate_scoring_manifest(
    config: dict[str, Any], specifications: dict[str, ProgramSpec]
) -> dict[str, Any]:
    path = Path(config["scoring_manifest"])
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    for name, spec in specifications.items():
        graph = rasp_to_graph.extract_rasp_graph(spec.program).graph
        actual = sorted(
            (
                graph.nodes[node_id][nodes.EXPR].name,
                type(graph.nodes[node_id][nodes.EXPR]).__name__,
            )
            for node_id in graph.nodes
        )
        registered_nodes = manifest["programs"][name]["nodes"]
        registered = sorted((node["name"], node["kind"]) for node in registered_nodes)
        if actual != registered:
            raise ValueError(f"scoring manifest graph mismatch for {name}")
        eligible = manifest["programs"][name]["eligible_variables"]
        if eligible != [spec.intervention_variable]:
            raise ValueError(f"scoring manifest eligibility mismatch for {name}")
        decisions = {
            node["name"]: node["decision"] for node in registered_nodes
        }
        if decisions[spec.intervention_variable] != "eligible":
            raise ValueError(f"intervention variable is not eligible for {name}")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def _first_write_site(
    cached: dict[tuple[int, ...], dict[str, Any]], dimensions: Sequence[int]
) -> tuple[int, list[float]]:
    site_maxima: list[float] | None = None
    for record in cached.values():
        previous = record["embeddings"]
        maxima = []
        for residual in record["residuals"]:
            delta = residual[:, :, list(dimensions)] - previous[:, :, list(dimensions)]
            maxima.append(float(np.max(np.abs(delta))))
            previous = residual
        if site_maxima is None:
            site_maxima = maxima
        else:
            site_maxima = [max(old, new) for old, new in zip(site_maxima, maxima)]
    if site_maxima is None:
        raise ValueError("empty cache")
    active = [site for site, value in enumerate(site_maxima) if value > 1e-6]
    if not active:
        raise ValueError("variable has no detected write site")
    return active[0], site_maxima


def _unrelated_dimensions(
    labels: Sequence[str], excluded: Iterable[int], count: int, preferred: str
) -> tuple[int, ...]:
    excluded_set = set(excluded)
    preferred_dims = [
        i
        for i, label in enumerate(labels)
        if i not in excluded_set
        and (
            _label_stem(label) == preferred
            or _label_stem(label).startswith(f"{preferred}_")
        )
    ]
    candidates = preferred_dims + [
        i for i in range(len(labels)) if i not in excluded_set and i not in preferred_dims
    ]
    if len(candidates) < count:
        raise ValueError("not enough unrelated dimensions")
    return tuple(candidates[:count])


def _cache_domain(model: Any, domain: Sequence[tuple[int, ...]]) -> dict[tuple[int, ...], dict[str, Any]]:
    cached = {}
    for sequence in domain:
        output = model.apply([model.input_encoder.bos_token, *sequence])
        final, residuals = forward_from_embeddings(
            np.asarray(output.input_embeddings), model.params, model.model_config
        )
        cached[sequence] = {
            "decoded": output.decoded[1:],
            "embeddings": np.asarray(output.input_embeddings),
            "tracr_residuals": [np.asarray(item) for item in output.residuals],
            "residuals": residuals,
            "final": final,
        }
    return cached


def _clean_metrics(
    spec: ProgramSpec,
    model: Any,
    domain: Sequence[tuple[int, ...]],
    cached: dict[tuple[int, ...], dict[str, Any]],
    output_dimensions: Sequence[int],
    tolerance: float,
) -> dict[str, Any]:
    counts = {
        "sequences": len(domain),
        "cells": sum(len(sequence) for sequence in domain),
        "python_rasp_correct_cells": 0,
        "rasp_tracr_correct_cells": 0,
        "python_tracr_correct_cells": 0,
        "manual_tracr_correct_cells": 0,
    }
    max_errors = {
        "python_rasp": 0.0,
        "rasp_tracr": 0.0,
        "python_tracr": 0.0,
        "manual_tracr": 0.0,
        "manual_residual": 0.0,
    }
    sequence_exact = {key: 0 for key in ["python_rasp", "rasp_tracr", "python_tracr", "manual_tracr"]}
    counterexamples = []

    for sequence in domain:
        python_output = spec.oracle(sequence)
        rasp_output = list(spec.program(list(sequence)))
        tracr_output = cached[sequence]["decoded"]
        manual_output = decode_residual(
            cached[sequence]["final"],
            model.residual_labels,
            output_dimensions,
            spec.output_kind,
        )
        pairs = {
            "python_rasp": (python_output, rasp_output),
            "rasp_tracr": (rasp_output, tracr_output),
            "python_tracr": (python_output, tracr_output),
            "manual_tracr": (manual_output, tracr_output),
        }
        for name, (left, right) in pairs.items():
            correct = [
                _equal([left_value], [right_value], tolerance)
                for left_value, right_value in zip(left, right)
            ]
            counts[f"{name}_correct_cells"] += sum(correct)
            sequence_exact[name] += int(all(correct))
            max_errors[name] = max(max_errors[name], _max_abs_error(left, right))
            if not all(correct) and len(counterexamples) < 20:
                counterexamples.append(
                    {"comparison": name, "input": list(sequence), "left": left, "right": right}
                )

        for manual_residual, tracr_residual in zip(
            cached[sequence]["residuals"], cached[sequence]["tracr_residuals"]
        ):
            max_errors["manual_residual"] = max(
                max_errors["manual_residual"],
                float(np.max(np.abs(manual_residual - tracr_residual))),
            )

    return {
        "counts": counts,
        "sequence_exact": sequence_exact,
        "max_abs_error": max_errors,
        "counterexamples": counterexamples,
    }


def _intervention_metrics(
    spec: ProgramSpec,
    model: Any,
    domain: Sequence[tuple[int, ...]],
    cached: dict[tuple[int, ...], dict[str, Any]],
    variable_dimensions: Sequence[int],
    output_dimensions: Sequence[int],
    write_site: int,
    tolerance: float,
    control_seed: int,
    control_draws: int,
) -> dict[str, Any]:
    labels = model.residual_labels
    excluded = set(variable_dimensions) | set(output_dimensions)
    unrelated_preference = "indices" if spec.name == "mirror_equal" else "tokens"
    unrelated = _unrelated_dimensions(
        labels, excluded, len(variable_dimensions), unrelated_preference
    )

    counts = {
        "interventions": 0,
        "changed_interventions": 0,
        "changed_cells": 0,
        "changed_cells_correct": 0,
        "sequence_exact": 0,
        "same_value_interventions": 0,
        "same_value_sequences_preserved": 0,
        "noop_interventions": 0,
        "noop_sequences_preserved": 0,
        "wrong_position_controls": 0,
        "wrong_position_outputs_preserved": 0,
        "unrelated_subspace_controls": 0,
        "unrelated_subspace_sequences_preserved": 0,
    }
    counterexamples = []
    changed_cases = []

    by_length: dict[int, list[tuple[int, ...]]] = {}
    for sequence in domain:
        by_length.setdefault(len(sequence), []).append(sequence)

    for length, sequences in by_length.items():
        for base in sequences:
            base_expected = spec.oracle(base)
            for source in sequences:
                for position in range(length):
                    counts["interventions"] += 1
                    expected = spec.intervened_oracle(base, source, position)
                    changed_positions = [
                        index
                        for index, (before, after) in enumerate(zip(base_expected, expected))
                        if not _equal([before], [after], tolerance)
                    ]
                    source_values = cached[source]["residuals"][write_site][
                        0, position + 1, list(variable_dimensions)
                    ]
                    patch = Patch(
                        site=write_site,
                        position=position + 1,
                        dimensions=tuple(variable_dimensions),
                        values=source_values,
                    )
                    patched_final, _ = forward_from_embeddings(
                        cached[base]["embeddings"],
                        model.params,
                        model.model_config,
                        patch,
                    )
                    actual = decode_residual(
                        patched_final,
                        labels,
                        output_dimensions,
                        spec.output_kind,
                    )
                    exact = _equal(actual, expected, tolerance)
                    counts["sequence_exact"] += int(exact)

                    if changed_positions:
                        changed_cases.append(
                            {
                                "base": base,
                                "source": source,
                                "position": position,
                                "expected": expected,
                                "changed_positions": changed_positions,
                            }
                        )
                        counts["changed_interventions"] += 1
                        counts["changed_cells"] += len(changed_positions)
                        counts["changed_cells_correct"] += sum(
                            _equal([actual[index]], [expected[index]], tolerance)
                            for index in changed_positions
                        )
                    else:
                        counts["same_value_interventions"] += 1
                        counts["same_value_sequences_preserved"] += int(
                            _equal(actual, base_expected, tolerance)
                        )

                    if not exact and len(counterexamples) < 20:
                        counterexamples.append(
                            {
                                "kind": "semantic_patch",
                                "base": list(base),
                                "source": list(source),
                                "position": position,
                                "expected": expected,
                                "actual": actual,
                            }
                        )

                    if source == base:
                        counts["noop_interventions"] += 1
                        counts["noop_sequences_preserved"] += int(
                            _equal(actual, base_expected, tolerance)
                        )

                    if changed_positions and position + 1 < length:
                        wrong_position = position + 2
                        wrong_values = cached[source]["residuals"][write_site][
                            0, wrong_position, list(variable_dimensions)
                        ]
                        wrong_patch = Patch(
                            site=write_site,
                            position=wrong_position,
                            dimensions=tuple(variable_dimensions),
                            values=wrong_values,
                        )
                        wrong_final, _ = forward_from_embeddings(
                            cached[base]["embeddings"],
                            model.params,
                            model.model_config,
                            wrong_patch,
                        )
                        wrong_actual = decode_residual(
                            wrong_final, labels, output_dimensions, spec.output_kind
                        )
                        counts["wrong_position_controls"] += 1
                        counts["wrong_position_outputs_preserved"] += int(
                            _equal(
                                [wrong_actual[position]],
                                [base_expected[position]],
                                tolerance,
                            )
                        )

                    if changed_positions:
                        unrelated_values = cached[source]["residuals"][write_site][
                            0, position + 1, list(unrelated)
                        ]
                        unrelated_patch = Patch(
                            site=write_site,
                            position=position + 1,
                            dimensions=unrelated,
                            values=unrelated_values,
                        )
                        unrelated_final, _ = forward_from_embeddings(
                            cached[base]["embeddings"],
                            model.params,
                            model.model_config,
                            unrelated_patch,
                        )
                        unrelated_actual = decode_residual(
                            unrelated_final, labels, output_dimensions, spec.output_kind
                        )
                        counts["unrelated_subspace_controls"] += 1
                        counts["unrelated_subspace_sequences_preserved"] += int(
                            _equal(unrelated_actual, base_expected, tolerance)
                        )

    random_candidates = [
        index
        for index in range(len(labels))
        if index not in set(variable_dimensions) | set(output_dimensions)
    ]
    matched_subspaces = list(
        itertools.combinations(random_candidates, len(variable_dimensions))
    )
    random_rng = np.random.default_rng(control_seed)
    if len(matched_subspaces) > control_draws:
        selected = random_rng.choice(
            len(matched_subspaces), size=control_draws, replace=False
        )
        matched_subspaces = [matched_subspaces[int(index)] for index in selected]

    random_cells = 0
    random_cells_correct = 0
    for dimensions in matched_subspaces:
        for case in changed_cases:
            position = case["position"]
            values = cached[case["source"]]["residuals"][write_site][
                0, position + 1, list(dimensions)
            ]
            patched_final, _ = forward_from_embeddings(
                cached[case["base"]]["embeddings"],
                model.params,
                model.model_config,
                Patch(write_site, position + 1, dimensions, values),
            )
            actual = decode_residual(
                patched_final, labels, output_dimensions, spec.output_kind
            )
            random_cells += len(case["changed_positions"])
            random_cells_correct += sum(
                _equal([actual[index]], [case["expected"][index]], tolerance)
                for index in case["changed_positions"]
            )

    grouped_case_indices: dict[tuple[int, int], list[int]] = {}
    for index, case in enumerate(changed_cases):
        key = (len(case["base"]), case["position"])
        grouped_case_indices.setdefault(key, []).append(index)

    shuffled_rng = np.random.default_rng(control_seed)
    shuffled_cells = 0
    shuffled_cells_correct = 0
    for _ in range(control_draws):
        shuffled_sources: dict[int, tuple[int, ...]] = {}
        for indices in grouped_case_indices.values():
            permutation = shuffled_rng.permutation(len(indices))
            for target_offset, source_offset in enumerate(permutation):
                shuffled_sources[indices[target_offset]] = changed_cases[
                    indices[int(source_offset)]
                ]["source"]
        for index, case in enumerate(changed_cases):
            position = case["position"]
            values = cached[shuffled_sources[index]]["residuals"][write_site][
                0, position + 1, list(variable_dimensions)
            ]
            patched_final, _ = forward_from_embeddings(
                cached[case["base"]]["embeddings"],
                model.params,
                model.model_config,
                Patch(
                    write_site,
                    position + 1,
                    tuple(variable_dimensions),
                    values,
                ),
            )
            actual = decode_residual(
                patched_final, labels, output_dimensions, spec.output_kind
            )
            shuffled_cells += len(case["changed_positions"])
            shuffled_cells_correct += sum(
                _equal([actual[position]], [case["expected"][position]], tolerance)
                for position in case["changed_positions"]
            )

    def ratio(numerator: str, denominator: str) -> float | None:
        return (
            counts[numerator] / counts[denominator]
            if counts[denominator]
            else None
        )

    true_iia = ratio("changed_cells_correct", "changed_cells")
    random_iia = random_cells_correct / random_cells if random_cells else None
    shuffled_iia = shuffled_cells_correct / shuffled_cells if shuffled_cells else None

    return {
        "write_site": write_site,
        "variable_dimensions": list(variable_dimensions),
        "unrelated_control_dimensions": list(unrelated),
        "counts": counts,
        "metrics": {
            "changed_case_iia": true_iia,
            "sequence_iia": ratio("sequence_exact", "interventions"),
            "same_value_specificity": ratio(
                "same_value_sequences_preserved", "same_value_interventions"
            ),
            "noop_specificity": ratio(
                "noop_sequences_preserved", "noop_interventions"
            ),
            "wrong_position_specificity": ratio(
                "wrong_position_outputs_preserved", "wrong_position_controls"
            ),
            "unrelated_subspace_specificity": ratio(
                "unrelated_subspace_sequences_preserved",
                "unrelated_subspace_controls",
            ),
            "random_subspace_changed_case_iia": random_iia,
            "shuffled_alignment_changed_case_iia": shuffled_iia,
            "true_minus_random_subspace_iia": (
                true_iia - random_iia
                if true_iia is not None and random_iia is not None
                else None
            ),
            "true_minus_shuffled_alignment_iia": (
                true_iia - shuffled_iia
                if true_iia is not None and shuffled_iia is not None
                else None
            ),
        },
        "random_subspace_control": {
            "seed": control_seed,
            "draws": len(matched_subspaces),
            "candidate_dimensions": random_candidates,
            "matched_subspaces": [list(item) for item in matched_subspaces],
            "changed_cells": random_cells,
            "changed_cells_correct": random_cells_correct,
        },
        "shuffled_alignment_control": {
            "seed": control_seed,
            "draws": control_draws,
            "scope": "source activations permuted within length and position",
            "changed_cells": shuffled_cells,
            "changed_cells_correct": shuffled_cells_correct,
        },
        "counterexamples": counterexamples,
    }


def run_calibration(config: dict[str, Any]) -> dict[str, Any]:
    tolerance = float(config["numeric_tolerance"])
    domain = enumerate_domain(config["vocab"], config["lengths"])
    specifications = build_programs()
    scoring_manifest = _validate_scoring_manifest(config, specifications)
    results: dict[str, Any] = {}

    for name, program_config in config["programs"].items():
        spec = specifications[name]
        if bool(program_config["causal"]) != spec.causal:
            raise ValueError(f"causal configuration mismatch for {name}")
        model = compiling.compile_rasp_to_model(
            spec.program,
            vocab=set(config["vocab"]),
            max_seq_len=int(config["max_seq_len"]),
            causal=spec.causal,
            compiler_bos=config["compiler_bos"],
            compiler_pad=config["compiler_pad"],
            mlp_exactness=int(config["mlp_exactness"]),
        )
        output_dimensions = find_label_dimensions(
            model.residual_labels, spec.output_variable
        )
        variable_dimensions = find_label_dimensions(
            model.residual_labels, spec.intervention_variable
        )
        cached = _cache_domain(model, domain)
        write_site, write_site_maxima = _first_write_site(cached, variable_dimensions)
        clean = _clean_metrics(
            spec, model, domain, cached, output_dimensions, tolerance
        )
        interventions = _intervention_metrics(
            spec,
            model,
            domain,
            cached,
            variable_dimensions,
            output_dimensions,
            write_site,
            tolerance,
            int(config["control_seed"]),
            int(config["control_draws"]),
        )
        results[name] = {
            "causal": spec.causal,
            "model_config": {
                "num_layers": model.model_config.num_layers,
                "num_heads": model.model_config.num_heads,
                "key_size": model.model_config.key_size,
                "mlp_hidden_size": model.model_config.mlp_hidden_size,
                "layer_norm": model.model_config.layer_norm,
            },
            "parameter_sha256": _parameter_hash(model.params),
            "parameter_stats": _parameter_stats(model.params),
            "residual_labels": list(model.residual_labels),
            "output_dimensions": list(output_dimensions),
            "intervention_dimensions": list(variable_dimensions),
            "write_site_max_abs_delta": write_site_maxima,
            "clean": clean,
            "interventions": interventions,
        }

    all_passed = True
    for result in results.values():
        clean = result["clean"]
        interventions = result["interventions"]["metrics"]
        cells = clean["counts"]["cells"]
        all_passed &= clean["counts"]["python_rasp_correct_cells"] == cells
        all_passed &= clean["counts"]["rasp_tracr_correct_cells"] == cells
        all_passed &= clean["counts"]["manual_tracr_correct_cells"] == cells
        all_passed &= clean["max_abs_error"]["manual_residual"] <= tolerance
        all_passed &= result["parameter_stats"]["all_finite"]
        all_passed &= (interventions["changed_case_iia"] or 0.0) >= 0.99
        all_passed &= (interventions["same_value_specificity"] or 0.0) >= 0.99
        all_passed &= (interventions["noop_specificity"] or 0.0) == 1.0
        all_passed &= (interventions["true_minus_random_subspace_iia"] or 0.0) >= 0.30
        all_passed &= (interventions["true_minus_shuffled_alignment_iia"] or 0.0) >= 0.30

    return {
        "schema_version": 1,
        "status": "passed" if all_passed else "failed",
        "config": config,
        "scoring_manifest": scoring_manifest,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "jax": jax.__version__,
            "haiku": importlib.metadata.version("dm-haiku"),
            "chex": importlib.metadata.version("chex"),
            "tracr": importlib.metadata.version("tracr"),
        },
        "domain": {
            "sequences": len(domain),
            "cells": sum(len(sequence) for sequence in domain),
        },
        "programs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    result = run_calibration(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": result["status"],
        "output": str(args.output),
        "programs": {
            name: {
                "changed_case_iia": data["interventions"]["metrics"]["changed_case_iia"],
                "same_value_specificity": data["interventions"]["metrics"]["same_value_specificity"],
                "clean_max_abs_error": data["clean"]["max_abs_error"]["python_tracr"],
            }
            for name, data in result["programs"].items()
        },
    }, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
