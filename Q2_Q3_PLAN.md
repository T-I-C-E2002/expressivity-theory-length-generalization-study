# Development plan: conclude Q2, start Q3

Written 2026-12-20. Status: proposal for Begüm and Bartu to agree on. No code has been changed.

## 1. Where we are

| Question | State | Evidence |
|---|---|---|
| Q1: where does it break? | Suggestive, confounded | Legacy runs in `expressivity-theory/runs/` (no checkpoints). Every A₅ run has `break99` ≤ `Tcur_final` − 1, so the frontier is confounded with how far the curriculum got. The curriculum stalled at 2^L + 1 for A₅ L = 1–3, which hints at a depth limit but does not show one. |
| Q2: which algorithm? | Methods ready, one result | `research/a2`: Tracr-calibrated IIA pipeline (G3/G4), reproducible training (G6/G7), one A₅ L2 checkpoint (G8). G9 rejects sequential accumulation (0/3,540). No program has been frozen or validated (G10), and no failure has been predicted in advance (G11). |
| Q3: make it exact | Not started | Tracr environment exists and is pinned. |

Compute is no longer the constraint (A100s). The binding constraints are the frontier confound, the single seed, and the absence of a frozen, validated program.

## 2. Target claims

The paper's claims, in the order they must be established. Each has a falsifier, and a falsified claim changes the paper, not the threshold.

| ID | Claim | Falsifier |
|---|---|---|
| C0 | For A₅, the breaking length is set by depth **inside the training distribution**: positions ≥ c(L) stay near chance even when trained on, and c(L) does not grow with training length or steps. S₃ and Z₂ do not show this. | A₅ positions beyond c(L) are eventually learned in-distribution with more steps or longer training sequences. |
| C1 | Each competent A₅ checkpoint implements a short ordered block-composition program P, frozen before testing, that passes G10: held-out agreement ≥ 0.995, macro changed-case IIA ≥ 0.90, true-minus-control gap ≥ 0.30. | No program family passes G10 for most seeds. |
| C2 | P's coverage predicts the measured breaking length across seeds, depths and widths. P also predicts **which** inputs fail past the frontier and **what wrong answer** the model gives. | Predicted coverage misses the measured frontier, or P's error predictions are no better than the alternatives. |
| C3 | At least one failure predicted from a frozen P is registered in `experiment_log.jsonl` before the checkpoint is queried, then confirmed (G11). | The registered prediction fails. Report it either way. |
| C4 | Signature methods (Li, Guo & Andreas 2025) give the same label ("AA") to models whose programs, and therefore coverage, differ. | Signatures already separate every program family we find. Then drop C4. |
| C5 (Q3) | A model derived from P is exact on **all** inputs up to length N, with a checkable certificate. | No route reaches a certificate. |

Positioning against Li et al.: their models have more depth than the input needs (2¹² ≫ 100), their cutoffs track training length, and their evidence is signatures. Ours are too shallow for the input, the breaking length comes from the extracted program, the evidence is causal and exhaustive where feasible, and the program is compiled back into an exact model.

## 3. Governance

- `research/a2/experiment_plan.md` caps runs at 1,000 steps and forbids seed sweeps without approval. With Bartu's agreement, this plan is that approval for Phases 1 and 2. Record the decision as an entry in `research/a2/experiment_log.jsonl`.
- Keep a2's evidence standards unchanged: preregistered predictions, IIA on changed cases with explicit denominators, matched random and shuffled controls, append-only log, hashes for every checkpoint and alignment.
- Work happens on the `q2-q3` branch, which starts empty. Code is copied in from `bartu-experiment` only when a phase needs it, into the layout in section 11. Paths in this plan such as `groups.py` or `a2calibration/group_prefix.py` refer to their `bartu-experiment` location until they have been moved.
- The `begum-dev` program-extraction result (Hillis–Steele, IIA 0.972 on the a2 checkpoint) is not in this repository. If that branch exists somewhere, push it; otherwise treat the result as never run.

## 4. Phase 0: GPU infrastructure (week 1)

**Status (2026-12-21).** Implemented on `q2-q3` in `src/gwp/` with 39 passing tests on CPU and MPS. The two CUDA tests and the A100 benchmark still need a CUDA machine (README, "Phase 0 on an A100 machine"). With default flags, CPU training is bit-identical to `bartu-experiment`'s `groups.py`.

| Task | Status |
|---|---|
| 0.1 Device support | Done. CPU/MPS agreement tested locally; CPU/CUDA agreement is `test_cuda_run_matches_cpu_closely`, still to run. |
| 0.2 Determinism | Done. CUDA resume equivalence is `test_cuda_resume_is_exact`, still to run. |
| 0.3 Sweep launcher | Done. The 20-run smoke sweep completes and `--verify` reports the registry consistent. |
| 0.4 Benchmark | Done as code; the A100 measurement is still to run. It prices `configs/phase1.yaml` (2,280 runs). |
| 0.5 Stopping rule | Done. `--eval-every 1000 --patience 20000 --min-delta 0.001` on a fixed in-distribution set. |
| 0.6 Colab notebook | Done. `notebooks/colab_a100.ipynb` runs 0.1–0.4 on one A100 and Phase 1 in stages (`--filter`), with all artifacts on Google Drive. |

Open choice for Phase 1: with the cosine schedule, a run that stops on the plateau rule stops before its learning rate has decayed. `--schedule constant` avoids that mismatch. `configs/phase1.yaml` keeps cosine, matching the legacy runs; decide before launch.

| Task | Detail | Done when |
|---|---|---|
| 0.1 Device support | Add `--device` to `groups.py`, move the model, batches and RoPE caches to it. Keep the CPU path bit-identical. | Existing 19 tests pass; one A₅ L2 run gives matching per-position accuracy on CPU and GPU within sampling error. |
| 0.2 Determinism | Fix seeds, disable TF32 for evaluation, record `torch` and CUDA versions in each manifest. | Resume equivalence test passes on GPU. |
| 0.3 Sweep launcher | One config file (YAML) defines a grid. The launcher runs several small models per GPU as separate processes, skips finished runs, and writes a registry (name, config hash, checkpoint hash, status). | 20-run dry grid completes and the registry is consistent. |
| 0.4 Benchmark | Time 1k steps at T = 64 for L = 2 and L = 6; measure how many processes per A100 still scale. | GPU-hour estimate for Phase 1 is recorded before launching it. |
| 0.5 Stopping rule | Stop a run when accuracy on every trained position has not improved by more than 0.1 points over 20k steps, or at 200k steps. Log per-position accuracy on the training distribution every 1k steps. | Implemented and tested on a tiny run. |

## 5. Phase 1: a clean training grid (weeks 2–3)

Purpose: settle C0 and produce every checkpoint Phase 2 analyzes.

**Main grid.** Groups Z₂, S₃, A₅, S₅. Depth L = 1–6. Fixed training length T_train ∈ {8, 16, 32, 64}, **no curriculum**. RoPE, d = 64, 4 heads, d_mlp = 512. 10 seeds. That is 4 × 6 × 4 × 10 = 960 runs. S₅ is added because it contains both a parity shortcut and A₅, which makes it the bridge to Li et al.

**Controls.**
- Curriculum that must finish: same settings, but the run only counts if `Tcur` reaches T_train. This checks whether the curriculum changes which program is learned (Li et al. found it did not).
- Width: d_mlp ∈ {128, 512, 2048, 4096} and d ∈ {64, 128} at L = 2, 3 for A₅. Legacy `A5_L2_d128` reached `break99 = 5` > 2², so a wider layer may compose more than two blocks.
- Positional encoding: learned and none, A₅ L = 2, 3.

**Measurements per run.** Per-position accuracy inside the training length (trained positions) and beyond it (untrained), the measured frontier c_hat, training curves per position, and the final checkpoint.

**Predictions to register before launch.**
- A₅: c_hat(L) is the same for every T_train > c_hat(L), and positions in [c_hat, T_train) stay near 1/60 in-distribution. At d_mlp = 512, c_hat(L) is near 2^L.
- S₃: c_hat(L) exceeds 2^L at small L (legacy: 4 at L1, 8 at L2). Z₂: c_hat = T_train for all L.
- S₅: parity is learned at every trained position; the state frontier resembles A₅'s.

**Decision point D1 (end of week 3).**
- C0 holds → proceed as planned.
- A₅ learns past 2^L in-distribution → C0 is false as stated. The paper becomes "which program lets a shallow model exceed 2^L", and Phase 2 focuses on the width runs.

## 6. Phase 2: conclude Q2 (weeks 3–9)

Each step is automated and run on every competent checkpoint, not just one.

### 2.1 Signature baseline (Li et al. methods)
Prefix substitution patching (normalized logit difference), suffix and window deletion, per-layer state probes, parity probes (S₃, S₅), attention-offset maps. Label each model AA, PAA or neither. This is the comparison column for C4, and it also sorts S₃ and S₅ models before the expensive steps.

### 2.2 Program discovery within a fixed grammar
Hypothesis space: an **interval program**. At each layer l and position t, the residual holds products of contiguous intervals, written S_l(t) = {[i, j]}. An interval at (l, t) is the product of an interval held at (l−1, s) and one at (l−1, t), older block on the left. The output at t reads the longest interval ending at t. Optional extra variables: a quotient value (parity for S₃ and S₅) and a coset value (see 2.5).

Procedure, on the discovery split only:
1. For each (l, t) and every interval [i, j] ⊆ [0, t], fit a linear probe for the product x_i⋯x_j and score it on held-out sequences. Keep intervals above a preregistered threshold. This gives the candidate S_l(t).
2. Find the composition source s for each kept interval from attention offsets and patching restricted to a single position.
3. Assemble P, check it is consistent with the grammar, and freeze it: write it to a file, hash it and log it.

Existing pieces to reuse: `a2calibration/group_prefix.py` (Hillis–Steele reference, stride schedules, ordered offsets, counterexamples), `probe_segments.py`, `probe_prefix_by_pos.py`, and the partitioning and alignment code in `a5_residual_experiment.py`.

### 2.3 Reading the program from the weights
Answers the "read it off the weights" part of Q2.
- Attention offsets without data: for RoPE, evaluate the QK circuit over relative offsets using mean query and key vectors. Predict which offset each head uses in each layer.
- Embeddings and the composition step: project embeddings and MLP inputs and outputs onto A₅'s irreducible representations (dimensions 1, 3, 3, 4, 5), following Chughtai, Chan & Nanda (2023). Ask which irreps carry the block products.
- Compare with 2.2: does the weight-derived program agree with the activation-derived one?

### 2.4 Causal validation (G10)
For every variable of P (each interval at each (l, t)):
- Interchange interventions on an aligned subspace, fitted on the alignment split. A second, unfitted alignment is the irrep subspace from 2.3.
- Changed-case IIA, same-value specificity, product-preserving specificity (same product from different tokens), non-commuting order pairs, wrong-position and matched-rank random controls.
- Thresholds as in `experiment_plan.md` Stage 10. Two fixed intervention batches must agree.

### 2.5 Behavioral fidelity, including errors
- **Exhaustive agreement** between model and P up to the largest feasible length: A₅ length 4 is 60⁴ ≈ 13M sequences, length 5 is ≈ 778M; both are feasible in batches on an A100.
- **Error values.** Past the frontier, P predicts the model's wrong answer: the product of the interval it does hold, not a random element. Test this on all errors, including the 38 length-3 errors of the a2 checkpoint.
- **Partial information past the frontier.** The a2 checkpoint is 19.5% accurate at position 4, far above 1/60. Measure accuracy at position 4 as a function of the omitted factor x₀ and its conjugacy class and A₄-coset (A₅ has five point stabilizers of order 12). Li et al. found S₅ states clustered by the position of one point (their Appendix D.2), which is a coset structure. If accuracy depends on the coset, add a coset variable to the grammar, as a new candidate ID.
- Compare P against alternatives by held-out log-likelihood of the model's outputs: pure Hillis–Steele, sequential, a fixed trailing window, and the AA signature model.

### 2.6 Prospective failure prediction (G11)
From each frozen P: construct inputs that P predicts will fail (identity suffix with g at t − C) and inputs past the frontier that P predicts will **succeed** (omitted product equal to e, or in the coset P tolerates). Register the expected outputs in the log, then evaluate. Successes past the frontier are the more convincing evidence, since no generic story predicts them.

### 2.7 Across seeds and settings
Run 2.1–2.6 on every competent checkpoint from Phase 1. Report:
- which program families occur, and how often per group and depth (weak vs. strong universality);
- predicted coverage vs. measured frontier for every run (main figure);
- for S₃ and S₅, whether P uses the parity quotient (the PAA analogue), and how its coverage differs from A₅'s.

### 2.8 Component map (optional for the paper)
Resample-ablate single heads and single neurons, and assign each to a variable of P. Extend `analyze_groups.py:head_ablation` instead of starting from scratch. Edge-level claims or ACDC only after G5 passes on Tracr.

**Q2 exit.** C0–C3 decided, C4 decided, figures for each. If C1 holds for at most a few seeds, report it as such; the paper can still stand on C0, C2 and the cross-seed distribution.

## 7. Phase 3: start Q3 (weeks 7–14, overlapping Phase 2)

What exactness can mean. A₅'s word problem is NC¹-complete (Barrington 1989), and log-precision fixed-depth transformers lie in TC⁰ (Merrill & Sabharwal 2023). So unless TC⁰ = NC¹, no fixed-depth model is exact on A₅ for **all** lengths. The A₅ target is therefore "exact on every input up to length N, at depth ⌈log₂ N⌉". For S₃ and Z₂, exactness at constant depth for all lengths is possible in principle, limited by attention precision at long lengths.

Routes, in order of risk:

| Route | What | Exit |
|---|---|---|
| 3a Compile | Compile the program family found in Phase 2 into weights. First with Tracr, where the composition step is a categorical lookup over 60 × 60 pairs. Then hand-set weights in our own architecture (`model.py`, RoPE, LayerNorm), so the exact model has the learned model's shape. | Compiled model exact on every input up to its coverage, checked exhaustively. |
| 3b Repair | Use the Phase 2 alignments to replace the learned composition with an exact one: decode the interval product from its subspace and write back a clean encoding. Chughtai et al. found that replacing neurons with exact representation matrices lowered loss. | Repaired checkpoint has no errors on the exhaustive domain, including the 38 length-3 errors. |
| 3c Train to exact | Depth ⌈log₂ T⌉ with a curriculum that must finish; auxiliary losses supervising the intervals of P; a looped (weight-shared) transformer whose number of iterations grows with length; intermediate tasks that steer the mechanism (Li et al., Sec. 5.3). | A trained model with no errors on the exhaustive domain. |
| 3d Certify | Two levels. (i) Bounded: exhaustive checking up to length 5 for A₅. (ii) Structural, using P as the induction invariant. Verify each composition step exactly on its finite input set (all 3,600 ordered pairs, with a logit margin). Bound attention so it selects the right source for every length ≤ N, with interval or bound-propagation arithmetic through LayerNorm. Together these imply exactness on all inputs up to N. | A certificate that an independent checker reruns. |

3a can start as soon as Phase 2 identifies the dominant program family (around week 7). 3b needs the G10 alignments. 3d(ii) is the most novel piece and the riskiest; start a design note early.

## 8. Timeline

| Weeks | Work | Decision |
|---|---|---|
| 1 | Phase 0 | GPU estimate recorded |
| 2–3 | Phase 1 grid | D1: C0 holds or pivot |
| 3–5 | 2.1 signatures, 2.2 discovery, 2.3 weights, on A₅ L2/L3 | First program frozen |
| 5–7 | 2.4 G10, 2.5 fidelity, 2.6 G11 on A₅ | D2: does C1 hold for A₅? |
| 7–9 | 2.7 across all checkpoints, S₃ and S₅ | Q2 claims settled |
| 7–10 | 3a compile, 3b repair | First exact model |
| 10–14 | 3c, 3d | Certificate, or a reported limit |

## 9. Risks

| Risk | Effect | Response |
|---|---|---|
| C0 false: A₅ learns past 2^L in-distribution | Regime claim gone | Pivot at D1 to programs that exceed 2^L; the width runs become central |
| Programs differ across seeds and few pass G10 | C1 weak | Report the distribution; C0 and C2 can carry the paper |
| Probes find intervals that interventions reject | Discovery is misleading | Already expected: G10 decides, probes only propose |
| Exhaustive checks become too expensive past length 5 | Bounded verification stops at 5 | Rely on the structural certificate (3d ii) |
| Overlap with D-RASP decompilation work | Novelty questioned | Our models do not length-generalize, and the failure is the object of study |

## 10. First two weeks, concretely

1. Agree this plan with Bartu; log the decision.
2. Begüm opens a branch for Phase 0.
3. Implement 0.1–0.5 with tests; run the benchmark.
4. Register the Phase 1 predictions in `experiment_log.jsonl`.
5. Launch the Phase 1 grid.
6. While it runs: write the interval-program representation and executor (2.2), with unit tests against `group_prefix.py`, and the signature baseline (2.1). Test both on the existing a2 checkpoint.

## 11. Code organization

The `q2-q3` branch starts from `bartu-experiment` (2c73909) with every file removed, so its history keeps the provenance. Nothing is copied until a phase needs it.

### Layout

```text
README.md
Q2_Q3_PLAN.md
pyproject.toml          # added with the first code; installs src/gwp in editable mode
src/gwp/                # "group word problems": the one importable package
  groups.py             # group tables, sampling, prefix products
  model.py              # transformer and hooks
  train.py              # training loop, checkpoints, curriculum, CLI
  evaluate.py           # streaming exhaustive and sampled evaluation
  reference.py          # Hillis–Steele, stride schedules, offsets, counterexamples
  sweep.py              # grid launcher and run registry (Phase 0.3)
  analysis/             # signatures, probes, programs, IIA, ablation (Phase 2)
  calibration/          # Tracr calibration (when recalibrating, or Phase 3a)
tests/                  # one test file per module, moved together with its module
configs/                # sweep grids and experiment configs
scripts/                # thin command-line entry points
docs/                   # theory, preregistration and findings
artifacts/registry.jsonl  # path + SHA-256 for every checkpoint and result; the files themselves are not in git
```

### Rules for bringing a file over

1. Copy with `git checkout bartu-experiment -- <path>`, then `git mv` it to its new place in the same commit. The commit message names the source path and `bartu-experiment@2c73909`.
2. A module comes with its tests. A move is done when those tests pass in the new location.
3. Checkpoints, activations and large result files stay out of git. Put them under `artifacts/` (ignored) and record their hashes in `artifacts/registry.jsonl`.
4. Relative links in copied documents are fixed in the same commit.

### Where each file goes

| On `bartu-experiment` | Goes to | When |
|---|---|---|
| `expressivity-theory/model.py` | `src/gwp/model.py` | Phase 0.1 |
| `expressivity-theory/groups.py` | split into `src/gwp/groups.py` (tables, sampling) and `src/gwp/train.py` (loop, checkpoints, CLI) | Phase 0.1 |
| `expressivity-theory/evaluate_group_checkpoint.py` | `src/gwp/evaluate.py` | Phase 0.1 |
| `research/a2/tests/test_group_training.py`, `test_model_hooks.py`, `test_group_checkpoint_evaluation.py` | `tests/` | With their modules, Phase 0.1 |
| `research/a2/src/a2calibration/group_prefix.py` and `tests/test_group_prefix.py` | `src/gwp/reference.py`, `tests/test_reference.py` | Phase 0 (needed by the Phase 1 predictions) |
| `research/a2/*.md`, `research/a2/experiment_log.jsonl` | `docs/a2/` | §10 step 1, to log the governance decision |
| `research/a2/runs/a5_l2_seed0/A5_L2_d64_T64_s0.pt` | `artifacts/`, registered by hash | When 2.1 is tested on it |
| `expressivity-theory/a5_residual_experiment.py` and its test | `src/gwp/analysis/iia.py`, `partition.py` | Phase 2.4 |
| `expressivity-theory/analyze_groups.py` | `src/gwp/analysis/attention.py` and `ablation.py` | Phases 2.1 and 2.8 |
| `expressivity-theory/probe_segments.py`, `probe_prefix_by_pos.py`, `probe_competent.py` | one module, `src/gwp/analysis/probes.py` | Phase 2.2 |
| `research/a2/src/a2calibration/tracr_calibration.py`, its test and `research/a2/configs/` | `src/gwp/calibration/`, `configs/calibration/` | When the pipeline changes enough to need recalibration, or Phase 3a |
| `expressivity-theory/iia_schedules.py` | Read for ideas in 2.4; merged only if needed | Phase 2.4 |
| `modadd.py`, `majority.py` | `src/gwp/calibration/` if a positive control is needed | Only if needed |
| `q2_a5_l2.py`, `z2_counting.py`, `continue_q1.py` (replaced by `--resume`), `plot_q1.py`, `followup.sh`, `jobs_q1.txt`, `FOURIER_GUIDE.md`, `fourier_walkthrough.ipynb`, both READMEs, `runs/`, `runs.zip`, `__MACOSX/`, `some_small_notes.txt` | Stay on `bartu-experiment` | Not moved |
