# A2 Repository Audit

Audit date: 2026-12-08

Audited commit: `4d8c53bd9dff60977f78b508fbec64dc588ad142`

Scope: group prefix-product length generalization and algorithm discovery under `expressivity-theory/`

## Status vocabulary

- **Established:** supported by source inspection, a mathematical check, or an exhaustive archived result.
- **Observed:** measured in an archived finite experiment, but not independently reproduced in this checkout.
- **Hypothesized:** a plausible interpretation that requires a discriminating experiment.
- **Rejected:** contradicted by source inspection, an archived counterexample, or a mathematical counterexample.
- **Open:** unresolved by the current repository.
- **Blocked:** cannot currently be evaluated because an artifact, dependency, or specification is missing.

## Executive assessment

- **Established:** The repository contains a compact decoder-only PyTorch transformer, finite-group task generators, training code, activation hooks, probes, ablations, and interchange interventions.
- **Established:** The group task, causal mask, BOS alignment, multiplication convention, prefix targets, and default RoPE implementation are internally consistent under static inspection.
- **Observed:** Archived Q1 artifacts show finite competent ranges followed by approximately group-chance accuracy. Depth generally extends the measured range for `S3` and `A5`, but not monotonically for `Z2`.
- **Critical qualification:** Most archived `S3` and `A5` runs did not advance their curriculum to the nominal training length 64. Their apparent failure frontiers therefore confound optimization/curriculum failure with length generalization.
- **Observed:** Archived Q2 results support product-related representations and model-specific block composition, but reject exact equality with the tested two-layer Hillis-Steele program.
- **Blocked:** No `.pt` model checkpoint is present in the repository, `runs.zip`, or inspected Git history. None of the archived mechanistic analyses can be independently rerun.
- **Blocked:** The live Python environment has no NumPy, PyTorch, Matplotlib, JAX, Haiku, or Tracr installation.
- **Established:** Existing scripts hard-code `/home/claude/runs`, while checked-in artifacts live in `expressivity-theory/runs` and the README describes `../runs`.

The repository is valuable as an evidence archive and a source of reusable analysis code. It is not currently an executable, checkpoint-complete reproduction package.

### Post-audit execution update

The environment statements below describe the system interpreter at audit time. The authorized `robocasa` Conda environment now provides Python 3.11.17, NumPy 2.2.5, PyTorch 2.7.1 with MPS, JAX 0.10.2, Haiku 0.0.17, Chex 0.1.92, and Tracr 1.0.0 pinned to commit `9ce2b8c82b6ba10e62e86cf6f390e7536d4fd2cd`. `pip check` passes. The group training path now has portable complete checkpoints and exact resume tests. The generated 25/100-step files are infrastructure benchmarks, not eligible scientific checkpoints; a trained A5 checkpoint is still unavailable. See [`findings.md`](findings.md).

## Repository and environment

### Git state

| Item | Verified state |
|---|---|
| Branch | `main`, tracking `origin/main` |
| HEAD | `4d8c53b` (`First Commit!`) |
| Recent history | Two commits: `4d8c53b`, `de2bba6` |
| Pre-existing worktree change | Untracked `some_small_notes.txt` |
| Project handout | `projects.pdf` not found |
| Existing research directory | None before this audit |

`some_small_notes.txt` is user-owned prior work and must remain untouched.

### Live machine

This table is the original system-interpreter snapshot, not the later Conda calibration environment.

| Item | Verified state |
|---|---|
| Operating system | macOS / Darwin |
| Processor | Apple M5 Max |
| Memory | 38,654,705,664 bytes, approximately 36 GiB |
| `python3` | Python 3.14.7 |
| `python` | Not found |
| NumPy | Not installed |
| PyTorch | Not installed |
| Matplotlib | Not installed |
| JAX | Not installed |
| Haiku | Not installed |
| CUDA | Not applicable on Apple silicon |
| PyTorch MPS status | Unverified because PyTorch is absent |

The current Python version is newer than the versions commonly supported by the historical Tracr/JAX stack. Dependency compatibility must be resolved in an isolated environment rather than by mutating the system interpreter.

## Repository architecture

The root README is descriptive only. Substantive work is in `expressivity-theory/`.

| File or directory | Role | Audit status |
|---|---|---|
| [`model.py`](../../expressivity-theory/model.py) | Transformer architecture and hooks | Correct and reusable under static inspection |
| [`groups.py`](../../expressivity-theory/groups.py) | Groups, task generation, training, evaluation | Core logic reusable; paths and checkpointing need repair |
| [`jobs_q1.txt`](../../expressivity-theory/jobs_q1.txt) | Intended 3-group by 4-depth sweep | Useful configuration record |
| [`continue_q1.py`](../../expressivity-theory/continue_q1.py) | Weight-only continuation | Scientifically limited and operationally fragile |
| [`plot_q1.py`](../../expressivity-theory/plot_q1.py) | Q1 plotting | Reusable after explicit artifact selection |
| [`analyze_groups.py`](../../expressivity-theory/analyze_groups.py) | Attention, probes, IIA, shuffling, ablation | Useful hypothesis-generation toolkit; IIA needs correction |
| [`q2_a5_l2.py`](../../expressivity-theory/q2_a5_l2.py) | Specialized A5 L2 test | Important archived experiment; one metric is mislabeled |
| [`probe_competent.py`](../../expressivity-theory/probe_competent.py) | Window-product probes | Reusable observational analysis |
| [`probe_prefix_by_pos.py`](../../expressivity-theory/probe_prefix_by_pos.py) | Position-specific prefix probes | Reusable observational analysis |
| [`probe_segments.py`](../../expressivity-theory/probe_segments.py) | Segment-product probes | Reusable; output naming lacks provenance |
| [`iia_schedules.py`](../../expressivity-theory/iia_schedules.py) | Block-prefix interventions | Reusable after stronger controls |
| [`z2_counting.py`](../../expressivity-theory/z2_counting.py) | Z2 counting hypothesis | Useful but position-confounded |
| [`modadd.py`](../../expressivity-theory/modadd.py) | Modular-addition calibration | Partial calibration; `lowattn` option is ineffective |
| [`majority.py`](../../expressivity-theory/majority.py) | Majority positive control | Useful task control; evaluation RNG needs separation |
| [`runs/`](../../expressivity-theory/runs) | Archived JSON, logs, text, and plot | Evidence archive without checkpoints |
| [`runs.zip`](../../expressivity-theory/runs.zip) | Duplicate run archive | Contains no checkpoints |

No dependency manifest, automated tests, CI configuration, dataset files, or checkpoint registry was found.

## Task and model audit

### Finite groups and multiplication order

The task generates a sequence `x` of group elements and predicts every left-to-right prefix product. For permutations, multiplication is implemented as

\[
(g*h)(i)=h[g[i]],
\]

so `g*h` means apply `g` first and then `h`. See [`groups.py:18-24`](../../expressivity-theory/groups.py#L18-L24).

The generated target at position `t` is

\[
y_t=x_0*x_1*\cdots*x_t.
\]

**Established:** Table construction and prefix generation use the same convention. Associativity permits re-parenthesization but not reordering for `S3` or `A5`.

Implemented groups are `Z2`, `S3`, `A5`, and `S5`; the audited sweep uses the first three.

### Token and target alignment

- A BOS token is prepended before the real sequence.
- Real token position `t` is activation position `t+1`.
- Output logits at BOS are discarded for task loss and evaluation.
- Prefix targets remain aligned with their corresponding real input tokens.

See [`groups.py:67-72`](../../expressivity-theory/groups.py#L67-L72) and [`README.md:27-32`](../../expressivity-theory/README.md#L27-L32).

### Transformer architecture

The model is a decoder-only pre-LN transformer with:

- token embeddings;
- optional learned positions or RoPE;
- causal multi-head softmax attention;
- residual attention and MLP updates;
- ReLU MLPs;
- final layer normalization;
- linear unembedding.

See [`model.py`](../../expressivity-theory/model.py).

- **Established:** The causal mask excludes future positions.
- **Established:** The default group experiments use RoPE.
- **Open:** Numerical equivalence with a standard PyTorch attention implementation has no test.
- **Open:** Unknown positional-mode strings silently select no positional encoding and should instead fail validation.

### Activation hooks

The model exposes the following reusable sites:

| Hook | Shape | Meaning |
|---|---|---|
| `resid_pre{l}` | `[B,T,d]` | Residual entering block `l` |
| `attn_out{l}` | `[B,T,d]` | Summed attention contribution |
| `head_out{l}` | `[B,H,T,d]` | Per-head projected residual contribution |
| `attn_pat{l}` | `[B,H,T,T]` | Attention probabilities |
| `mlp_post{l}` | `[B,T,d_mlp]` | Post-ReLU hidden activations |
| `mlp_out{l}` | `[B,T,d]` | MLP residual contribution |
| `resid_final` | `[B,T,d]` | Residual before final normalization |

Callbacks can return a replacement tensor, enabling activation patching and ablation. This is sufficient for node-level experiments but does not yet expose receiver-specific residual edges required by edge-level ACDC.

## Training and evaluation audit

### Training behavior

Group training uses AdamW, gradient clipping, warmup/cosine learning rate, and a curriculum that begins at length two. Curriculum length increases only when mean training-batch accuracy exceeds `0.97`.

The loop iterates over `steps + 1`. At step zero and the final scheduled step, the learning rate is zero. A nominal 4,000-step run therefore performs 4,001 loop iterations but only 3,999 positive-learning-rate updates.

### Evaluation behavior

Each position accuracy uses eight batches of 256 random examples, for 2,048 examples per position. `break99` and `break90` count the leading positions meeting the threshold, censored at the nominal training length `T`.

Consequences:

- `break99` and `break90` are Monte Carlo estimates, not exact competence bounds.
- The accuracy resolution is `1/2048`.
- No confidence intervals are reported.
- If `Ttest < T`, the code can report a frontier at `T` without evaluating all positions through `T`.
- The README's phrase "longest prefix length handled" omits thresholding, sampling error, and censoring.

## Reproducibility defects

### Critical blockers

1. **Missing checkpoints.** Every mechanistic script loads a `.pt` file, but no `.pt` artifact is present.
2. **Missing environment.** The repository has no dependency specification, and required scientific packages are absent.
3. **Nonportable paths.** Training and analysis scripts use `/home/claude/runs`; the checked-in artifacts live elsewhere.
4. **Nonfunctional documented sweep.** The README's Q1 command trains only `A5` depth 3, then `continue_q1.py` expects all 12 base runs to exist.

### High-impact provenance issues

- Continuation saves and loads model weights only. It does not restore optimizer, scheduler, RNG, or full curriculum state.
- Continuation resets NumPy and PyTorch seeds, starts a fresh optimizer, and starts a new warmup/cosine schedule.
- Re-running continuation reads the same base and overwrites `_c1`; it does not discover the latest checkpoint.
- `subprocess.run` return codes are ignored, while the script still prints completion.
- Run names omit heads, MLP width, position scheme, batch size, learning rate, weight decay, schedule, offset behavior, and step count.
- Different configurations can overwrite the same run name.
- Artifacts do not record Git SHA, command line, package versions, machine, or checkpoint checksum.
- Most headline plots use seed zero rather than aggregating independent seeds.

### Analysis validity issues

| Severity | Finding | Consequence |
|---|---|---|
| High | Generic Hillis-Steele IIA chooses positions not valid for the truncated program's exact-prefix domain | Empty A5 L2 IIA is not positive or negative evidence |
| High | `q2_a5_l2.py` compares a patched output to the symbolic base output when reporting `output_unchanged` | Field does not measure whether the neural output stayed unchanged |
| High | IIA includes cases where the symbolic intervention predicts no output change | Ordinary base accuracy can inflate IIA |
| Medium | `iia_schedules.py` does not consistently require clean base/source correctness | Intervention failures and base errors are mixed |
| Medium | Z2 count regression pools positions | Position can explain count without sequence-specific count encoding |
| Medium | Position-3 product variance has one sample per token pair with randomized earlier context | Within-product variance is context-confounded |
| Medium | Plotting silently falls back across requested, `_c1`, and base tags | One plot can combine different training histories |
| Low | Modular-addition `lowattn` is parsed but unused | Option is a no-op and can overwrite ordinary output |

## Archived artifacts

The inspected run bundle contains 75 entries: 41 JSON files, three `.log` files, 30 `.txt` files, and one PNG. All 41 JSON files parse. The 28 group-run JSON files have 128 position accuracies, and their stored aggregate metrics agree with recomputation from those arrays.

These checks establish internal artifact consistency, not checkpoint-level reproducibility.

## Q1 archived outcomes

The table follows the selection used by `plot_q1.py _c1`: use `_c1` where available, otherwise use the base artifact. `Z2` depth 2 is therefore a base run.

| Group | Depth | Artifact | Final curriculum | `break99` | `break90` | Accuracy 1-64 | Accuracy 65-128 |
|---|---:|---|---:|---:|---:|---:|---:|
| Z2 | 1 | `Z2_L1_d64_T64_s0_c1` | 63 | 38 | 46 | 0.891808 | 0.500801 |
| Z2 | 2 | `Z2_L2_d64_T64_s0` | 64 | 52 | 64 | 0.996521 | 0.500069 |
| Z2 | 3 | `Z2_L3_d64_T64_s0_c1` | 64 | 48 | 61 | 0.984734 | 0.500076 |
| Z2 | 4 | `Z2_L4_d64_T64_s0_c1` | 64 | 54 | 62 | 0.991325 | 0.499519 |
| S3 | 1 | `S3_L1_d64_T64_s0_c1` | 6 | 4 | 5 | 0.241219 | 0.166061 |
| S3 | 2 | `S3_L2_d64_T64_s0_c1` | 12 | 8 | 10 | 0.316971 | 0.166779 |
| S3 | 3 | `S3_L3_d64_T64_s0_c1` | 22 | 13 | 16 | 0.418152 | 0.166466 |
| S3 | 4 | `S3_L4_d64_T64_s0_c1` | 22 | 15 | 18 | 0.448608 | 0.169479 |
| A5 | 1 | `A5_L1_d64_T64_s0_c1` | 4 | 2 | 3 | 0.061188 | 0.016212 |
| A5 | 2 | `A5_L2_d64_T64_s0_c1` | 6 | 4 | 5 | 0.093246 | 0.017342 |
| A5 | 3 | `A5_L3_d64_T64_s0_c1` | 8 | 7 | 7 | 0.123917 | 0.016525 |
| A5 | 4 | `A5_L4_d64_T64_s0_c1` | 10 | 8 | 8 | 0.143898 | 0.016617 |

### Defensible Q1 conclusions

- **Observed:** Accuracy beyond the learned frontier approaches group chance: `1/2`, `1/6`, and `1/60`.
- **Observed:** Depth extends the measured frontier for `S3` and `A5` in the primary seed-zero family.
- **Observed:** Depth does not monotonically improve `Z2`; depth 2 has the largest `break90`.
- **Rejected:** These artifacts do not establish an expressivity-limited frontier after successful training through length 64 for `S3` or `A5`.
- **Open:** Whether equalizing curriculum success, compute, and seeds preserves the group/depth pattern.
- **Open:** Whether any formal theorem quantitatively predicts these particular frontiers.

### Majority positive control

The archived majority run reports:

- in-range accuracy: `1.0`;
- lengths 65-128: `0.9975967`;
- lengths 129-256: `0.9530716`;
- overall extrapolation: `0.9679133`.

- **Observed:** This architecture/training family can extrapolate on at least one counting-comparison task.
- **Open:** One task and one seed do not isolate the cause of the group-task failures.

## Q2 archived outcomes

### Specialized A5 L2 analysis

[`q2_a5_l2.json`](../../expressivity-theory/runs/q2_a5_l2.json) analyzes the base `A5_L2_d64_T64_s0` model, whose `break90` is four.

| Length | Evaluation | Sequence exact accuracy | Failures |
|---:|---|---:|---:|
| 1 | Exhaustive, 60 sequences | 1.0 | 0 |
| 2 | Exhaustive, 3,600 sequences | 1.0 | 0 |
| 3 | Exhaustive, 216,000 sequences | 0.9997870 | 46 |
| 4 | Random, 400,000 sequences | 0.9962525 | 1,499 |

**Rejected:** The checkpoint is not an exact implementation of the proposed program, even at length three.

Product-class variance explained in `resid_pre1` is approximately:

- position 1: `0.65395`, with first-token control `0.07692`;
- position 3: `0.44061`, with first-token control `0.07772`.

Random-source all-position IIA ranges from `0.8944` to `0.9546`. Same-product-source scores range from `0.9504` to `0.9640`, subject to the metric-labeling defect described above.

- **Hypothesized:** The residual contains useful adjacent-product information mixed with other variables.
- **Rejected:** The full residual is solely an exact adjacent-product variable.

### Segment probes and block interventions

- Continued checkpoints `A5_L2_d64_T64_s0_c1` and `A5_L3_d64_T64_s0_c1` show high adjacent-product decodability after the first layer. These results must not be attributed to the base A5 L2 checkpoint analyzed in `q2_a5_l2.json`.
- A5 L3 and L4 show selected larger prefix/block products in later layers.
- A5 L4 does not match one uniform pooled Hillis-Steele stage.
- Schedule-specific IIA is strong at several downstream positions but materially below one locally.
- Generic literal Hillis-Steele dependency signatures are mixed to negative, especially at intermediate A5 L3/L4 layers.

- **Hypothesized:** Some checkpoints use irregular, position-specific block composition.
- **Open:** Whether those block values are the complete causal state or correlated summaries.

### Z2 counting evidence

The archived Z2 analysis reports near shuffle invariance in the competent range and count-of-ones probe `R^2` values near one after early layers.

- **Hypothesized:** Z2 models use a count-derived representation.
- **Rejected:** Decodability and shuffle invariance alone establish a causal counter algorithm.
- **Open:** A position-controlled causal count intervention has not been run.

### Modular-addition calibration

The archived modular-addition run reports:

- full accuracy `0.98420`;
- selected-frequency accuracy `0.97759`;
- excluded-frequency accuracy `0.00689`;
- clock/pizza/combined fit `R^2` values `0.6769`, `0.6127`, and `0.6871`.

- **Observed:** The analysis detects computationally important Fourier structure.
- **Rejected:** It recovers a complete exact modular-addition mechanism.

## Claims ledger

### Established

- The source implements causal finite-group prefix products with a consistent multiplication convention.
- The transformer exposes useful node-level activation hooks and replacement callbacks.
- Archived A5 L2 behavior is not exact at length three.
- No checkpoint or executable dependency environment is available.

### Observed

- Archived accuracy eventually approaches group chance.
- Product and prefix variables are often linearly decodable.
- Some block-prefix interventions have high but non-unit agreement.
- Z2 activations contain strong count information.

### Hypothesized

- A5 checkpoints use approximate pair-product or irregular block-prefix states.
- Z2 checkpoints use a count-derived parity shortcut.
- Optimization and curriculum explain part of the Q1 group differences.

### Rejected

- Accuracy frontiers alone identify pointer doubling or Hillis-Steele.
- The tested A5 L2 checkpoint exactly implements the proposed two-layer scan.
- Existing Q1 artifacts isolate an expressivity limit for S3 or A5 after training through length 64.
- Linear probe accuracy establishes causal use.

### Open

- The algorithm implemented by any reproducibly available checkpoint.
- Replication across seeds and equalized training frontiers.
- A causal abstraction with high changed-case intervention agreement.
- A prospective failure prediction derived from a frozen extracted program.
- Exact repair or bounded/unbounded verification.

## Missing infrastructure

Before new model claims, the project needs:

- repository-relative or configurable run paths;
- an isolated, pinned dependency environment;
- full-state checkpointing including optimizer, schedule, curriculum, and RNG;
- configuration-complete run identifiers and manifests;
- unit tests for group laws, targets, masks, RoPE, hooks, and resume behavior;
- metrics separating task accuracy, model-program agreement, and intervention agreement;
- changed-case IIA with explicit denominators and negative controls;
- checkpoint and artifact hashes;
- an append-only prospective prediction log.

## Recommended minimal next experiment

Do not begin by retraining A5. First compile a tiny known RASP program with Tracr and ask whether the proposed analysis pipeline recovers its known semantic variables and causal dependencies.

Recommended calibration:

1. Compile a binary mirror-equality program over all sequences of lengths one through four.
2. Verify interpreter/compiled-model agreement on all 30 sequences and 98 non-BOS output cells.
3. Use compiler residual labels as ground-truth semantic alignments.
4. Run token-flip corruptions, subspace interventions, and changed-case IIA.
5. Include wrong-position, wrong-subspace, same-value, random-direction, and shuffled-alignment controls.
6. Stop before A5 work if the known circuit cannot be recovered.

This is the smallest experiment that tests the methodology rather than another accuracy curve. Detailed gates are specified in [`experiment_plan.md`](experiment_plan.md).
