# A2 Reproduced Findings

Execution date: 2026-12-08

Source commit: `4d8c53bd9dff60977f78b508fbec64dc588ad142`

## Status

| Gate | Decision | Evidence |
|---|---|---|
| G0 documentation | Pass | Archived observations, hypotheses, notation, gates, and falsifiers are separated in the four planning documents |
| G1 mathematical references | Pass | All finite-group and prefix-scan tests pass |
| G2 environment | Pass for the calibration environment | Pinned Tracr revision imports and executes in `robocasa`; `pip check` reports no broken requirements; fresh processes reproduce the calibration |
| G3 clean Tracr calibration | Pass | Both programs agree exhaustively across Python, RASP, Tracr, and the independent NumPy forward implementation |
| G4 semantic recovery | Pass | Every manifest-eligible variable passes node IIA and specificity; true alignments exceed seed-zero random and shuffled controls by at least 50 percentage points |
| G5 edge recovery | Not run | No edge-level claim is needed yet |
| G6 pipeline freeze | Pending source-controlled snapshot | Schemas, commands, and checksums are recorded, but a clean-checkout reproduction requires committing or otherwise packaging the currently untracked research files |
| G7 group infrastructure | Pass | Portable paths, complete atomic checkpoints, collision protection, fresh-process reload, and exact resume equivalence are tested |
| G8 learned A5 model | Eligible for preliminary extraction, curriculum-limited | The approved 4,000-update seed-zero checkpoint is exact at lengths 1-2 and 99.994% cell-accurate at length 3, but training curriculum reached only length 5 of 64 |

## Environment

The calibration ran in the existing `robocasa` Conda environment:

| Package or backend | Version or state |
|---|---|
| Python | 3.11.17 |
| NumPy | 2.2.5 |
| PyTorch | 2.7.1, MPS available |
| JAX / jaxlib | 0.10.2 / 0.10.2 |
| Haiku | 0.0.17 |
| Chex | 0.1.92 |
| Tracr | 1.0.0 at `9ce2b8c82b6ba10e62e86cf6f390e7536d4fd2cd` |
| Platform | `macOS-26.6.2-arm64-arm-64bit` |

NumPy was corrected from 2.4.6 to 2.2.5 because `robocasa==1.0.1` and Numba declare `<2.3`. After correction, `python -m pip check` reports `No broken requirements found`.

## Mathematical Tests

The dependency-light references cover repository-order finite-group multiplication, sequential prefix products, ordered Hillis-Steele scans, configurable stride schedules, represented offsets, dependencies, and constructive truncated-scan counterexamples. The complete suite passes:

```text
13 passed, 6 warnings in 4.09s
```

Eleven tests exercise the mathematical references and two compare the independent NumPy transformer forward pass with Tracr. The six warnings originate in Tracr's compiler assembly matrix products for `mirror_equal`; the resulting parameter arrays were separately checked and are all finite.

## Clean Calibration

The exhaustive domain is all 30 binary sequences of lengths one through four, containing 98 non-BOS output cells.

| Program | Mask | Python/RASP | RASP/Tracr | Manual/Tracr | Max residual error |
|---|---|---:|---:|---:|---:|
| `mirror_equal` | non-causal | 98/98 | 98/98 | 98/98 | `5.684341886080802e-14` |
| `prefix_one_fraction` | causal | 98/98 | 98/98 | 98/98 | `0.0` |

All 30 sequences are exact for every comparison. The largest Python/Tracr numerical discrepancy is `1.9868214962137642e-08` for prefix fractions, below the registered `1e-5` tolerance.

Both assembled models pass an explicit nonfinite-parameter gate:

| Program | Parameters | Largest absolute parameter | Parameter SHA-256 |
|---|---:|---:|---|
| `mirror_equal` | 11,995 | 100.0 | `4c8413e648998fd52035a8466513479c2d25b93c3e6d190c7824d97230d20a6c` |
| `prefix_one_fraction` | 753 | 100.0 | `afee44c6e07b5acb73dc51006dc3e0b571e8c82ce988afd424387451f4687f57` |

This passes G3, including maximum-length execution, finiteness, and fresh-process determinism.

## Semantic Interventions

Before the formal controlled run, the compiler graph inventory was frozen in `configs/tracr_scoring_manifest.json`. The manifest records every node and an inclusion or exclusion reason. `reverse` is the only eligible mirror intermediate: the length and opposite-index nodes are constant within a same-length, same-position intervention stratum, and selectors have no residual basis. `is_one` is the only eligible causal-prefix intermediate after excluding inputs, selectors, and the final output.

The intervention replaces only the compiler-labelled residual dimensions for one semantic variable at one non-BOS position, at that variable's first physical write site. Descendants are then recomputed by the remaining transformer layers.

| Program | Variable | Residual dimensions | Write site | Ordered interventions | Changed interventions | Changed output cells | Changed-case IIA |
|---|---|---|---:|---:|---:|---:|---:|
| `mirror_equal` | `reverse` | 29, 30 | 6 | 1,252 | 626 | 626 | 1.0 |
| `prefix_one_fraction` | `is_one` | 4 | 1 | 1,252 | 626 | 1,498 | 1.0 |

For both programs, sequence-level IIA, same-value specificity, no-op specificity, wrong-position specificity, and unrelated-subspace specificity are all 1.0. There are no counterexamples.

The registered seed-zero controls separate the true alignments from matched alternatives:

| Program | True IIA | Random matched-subspace IIA | True minus random | Shuffled-alignment IIA | True minus shuffled |
|---|---:|---:|---:|---:|---:|
| `mirror_equal` | 1.0 | 0.0290735 | 0.970927 | 0.499297 | 0.500703 |
| `prefix_one_fraction` | 1.0 | 0.0 | 1.0 | 0.499880 | 0.500120 |

Mirror equality uses 100 distinct sampled two-dimensional subspaces, totaling 62,600 changed-cell control comparisons. Prefix fraction has only nine distinct eligible alternative one-dimensional subspaces, all of which are tested, totaling 13,482 comparisons. Each shuffled baseline uses 100 source-activation permutations within length and position, totaling 62,600 mirror and 149,800 prefix changed-cell comparisons.

All G4 requirements are met: every eligible variable has a nonempty changed set; macro and per-variable changed-case IIA are 1.0; unchanged and no-op specificity are 1.0; and true alignment exceeds both random and shuffled controls by more than the required 30 percentage points. The additional causal transfer check passes under the same implementation.

## Reproducibility

Two fresh-process formal G4 runs after the NumPy correction are byte-identical:

```text
7c6da0429fd818f3a39ad0d661a59f1c4c7acc99e237e4227805145cd2b10eb7  results_g4.json
7c6da0429fd818f3a39ad0d661a59f1c4c7acc99e237e4227805145cd2b10eb7  results_g4_repeat.json
```

The earlier result files are retained as execution provenance. The controlled `results_g4.json` pair is canonical.

## Interpretation

The positive result is methodological, not a claim about trained group transformers. In compiled models, Tracr exposes the true residual basis and the exact model is constructed to implement the RASP graph. The experiment shows that the forward reconstruction, patch location, semantic oracle, changed-case denominator, and basic negative controls work in that known setting.

The causal prefix result is the more relevant transfer check for the group task, but it remains much simpler than noncommutative prefix products. A learned A5 model may distribute, rotate, duplicate, or approximate variables rather than place them in one compiler-labelled axis. Consequently, the Tracr result licenses using the metric implementation; it does not license assuming the same representation or algorithm in a learned checkpoint.

## Group Infrastructure

The G7 repair is intentionally concentrated in the executable training path:

- `--run-dir` has a repository-relative default and accepts arbitrary paths.
- `--pos` is restricted to `rope`, `learned`, or `none`; dimensions and positive counts are validated.
- `.pt` files atomically store model, optimizer, explicit warmup-cosine schedule, curriculum, training NumPy RNG, PyTorch RNG, next update, logs, resolved configuration, and Git state.
- Evaluation uses a separate deterministic stream with seed `10000 + training_seed`.
- `--steps` is the total optimizer-update count, `--stop-after` creates an intentional partial run, and `--resume` requires the same training configuration.
- Existing artifacts raise `FileExistsError` unless `--overwrite` is explicit.
- `continue_q1.py` now uses `sys.executable`, resolved paths, and checked subprocesses.
- The analysis loader accepts both historical weight-only files and new complete checkpoints.

The automated test interrupts a tiny Z2 run after three of six updates, resumes it in a fresh Python process, and compares it with an uninterrupted run. Model state, optimizer state, NumPy training RNG state, and evaluation outputs are bit-identical. A duplicate-name attempt is also rejected. Additional tests verify the new routing/content/composition hook boundaries and the streaming exhaustive evaluator. The complete suite now has 19 passing tests.

## Infrastructure Benchmarks

These runs test infrastructure and resource use; their accuracies are not scientific results.

| Run | Training regime | Internal seconds | Outer wall seconds | Process max RSS | Checkpoint |
|---|---|---:|---:|---:|---:|
| 25 updates | Registered curriculum start, `Tcur=2` | 3.390 | 5.55 | 1.022 GB | 2,117,388 bytes |
| 100 updates | Fixed `Tcur=64` worst case | 7.701 | 9.87 | 0.998 GB | 2,117,683 bytes |

Both use A5, two layers, width 64, four heads, MLP width 512, RoPE, batch 64, nominal train length 64, test length 128, learning rate 0.002, weight decay 0.01, and seed zero. The 100-step run fixes length 64 instead of using the curriculum so its timing covers the expensive late-training regime.

Conservatively scaling the full 7.701-second fixed-length measurement, including evaluation and unusually frequent benchmark checkpoint writes, gives approximately 308 seconds or 5.2 minutes for 4,000 updates. This is an upper-style operational estimate rather than a guarantee. Expected peak process RSS is about 1.0 GB and checkpoint size about 2.12 MB, comfortably within the machine's capacity.

## A5 L2 Seed-Zero Checkpoint

The approved registered run completed 4,000 updates in 270.3 internal seconds and 272.4 wall seconds, using approximately 1.24 GB peak RSS. It produced checkpoint SHA-256 `59d44cc12497c74ded46bbd92ca536d762c166c281cd6069f73eb01b707272fb`.

The model has a sharp short-prefix frontier:

| Evaluation | Result |
|---|---:|
| Sampled `break99` | 4 |
| Sampled positions 0-2 | 100% each |
| Sampled position 3 | 99.5605% |
| Sampled position 4 | 19.5313% |
| Sampled position 5 | 1.8555% |
| Exhaustive length 1 | 60/60 exact sequences |
| Exhaustive length 2 | 3,600/3,600 exact sequences |
| Exhaustive length 3 | 215,962/216,000 exact sequences |
| Exhaustive length-3 cells | 647,962/648,000, or 99.9941% |

All 38 exhaustive length-3 errors occur at the final position and are preserved in `runs/a5_l2_seed0/exhaustive_l1_l3.json`. Parameters and evaluated logits are finite, and the complete checkpoint reloads successfully.

The checkpoint meets the written competence floor for preliminary extraction: lengths 1-2 are exact, length-3 metrics are recorded, sampled positions 0-3 exceed 99%, and `break99=4`. It is not a clean length-generalization result. The curriculum reached only length 5 of the nominal 64, so the frontier still conflates incomplete optimization/curriculum progression with extrapolation. Any mechanism claim must be explicitly scoped to this trained checkpoint and its finite competent domain.

## Next Gate

G5 remains optional. The next research action is to freeze discovery, alignment-validation, causal-test, and prospective-failure partitions for this checkpoint before inspecting activations. Initial discovery should target a residual group-valued prefix or segment state. Fourier structure requires held-out equivariance, held-out compositionality, and changed-case causal agreement; Hillis-Steele remains a negative control. No additional training run or seed sweep is justified yet.
