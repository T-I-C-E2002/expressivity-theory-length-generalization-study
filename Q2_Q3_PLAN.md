# Development plan: conclude Q2, start Q3

Written 2026-12-20; revised 2026-12-21 after the CPU validation run (section 1). Status: proposal for Begüm and Bartu to agree on. Phase 0 is implemented on `q2-q3`. Section 6 sets out how Q2 is concluded from both branches.

## 1. Where we are

| Question | State | Evidence |
|---|---|---|
| Q1: where does it break? | Original C0 not supported; restated (section 2) | Legacy runs in `expressivity-theory/runs/` (no checkpoints). Every A₅ run has `break99` ≤ `Tcur_final` − 1, so the frontier is confounded with how far the curriculum got. The fixed-length CPU validation (`q2q3-validation-cpu-001`, below) removes that confound but did not train to convergence. |
| Q2: which algorithm? | One program family seen across checkpoints (H-BLOCK); none at G10 yet | **Bartu (`research/a2`):** Tracr-calibrated IIA pipeline (G3/G4), reproducible training (G6/G7), checkpoint K1 (G8). G9: position 2 does not read position 1 (0/3,540), consistent with Hillis–Steele. Legacy L3/L4 analyses show anchor programs. **Begüm (`q2-q3`):** anchor [0,2] + window [3,5] at K2's frontier (whole-vector IIA 0.97 / 0.996, replicated). No program has passed G10 or G11. Route to conclusion: section 6. |
| Q3: make it exact | Started 2026-12-21: [Q3_PLAN.md](Q3_PLAN.md) | Step 1 (exhaustive check of K2 at lengths 4 and 5, `q3-k2-exhaustive-001`) approved by Bartu and running. Tracr environment exists and is pinned. |

**Combined evidence from both branches:** [docs/evidence_synthesis.md](docs/evidence_synthesis.md). Every A₅ checkpoint whose frontier mechanism has been identified (two legacy L3/L4 models, one L2 Hillis–Steele model, and the L2 T8 checkpoint) fits an anchor-and-window program, Bartu's H-BLOCK. Its coverage (anchor prefix + window) equals the measured frontier in all four.

Compute is no longer the constraint (A100s). The binding constraints are the frontier confound, the single seed, and the absence of a frozen, validated program.

**CPU validation, 2026-12-21** (`q2q3-validation-cpu-001`, preregistered in commit 5ae4c1e, outcome in 610a2a2). 15 runs, fixed training length with no curriculum, d = 64, 4 heads, d_mlp = 512, cosine schedule over 100k steps. c_in is the first trained position whose in-distribution accuracy is below 0.99, i.e. the number of elements the model multiplies correctly.

| Setting | c_in (seeds 0, 1, 2) | 2^L |
|---|---|---|
| A₅ L2, T 8 | **6**, 3, 4 | 4 |
| A₅ L2, T 16 | 4, 4, 4 | 4 |
| A₅ L3, T 16 | 6, 6, 5 | 8 |
| A₅ L3, T 8 | 8, 7, 8 | 8 |
| S₃ L2, T 16 | 12, 16, 12 | 4 |

Under the preregistered rule the C0 preview was **not supported** (P1 failed; the rejection rule was not met). Three findings shape this revision:
1. **2^L is not a ceiling.** A₅ L2 T8 seed 0 is ≥ 0.996 at positions 0–5 on the independent evaluation set (6 elements with 2 layers), and position 6 was still rising. A layer can combine more than two blocks.
2. **The frontier moved with the training length.** At the same depth, T = 16 gave lower c_in than T = 8 (L2: 4 vs 3–6; L3: 5–6 vs 7–8). L3 at T = 16 stays below its own 2^L.
3. **The runs did not converge.** 13 of 15 hit the step budget while still improving, so every c_in is a lower bound. Findings 1 and 2 may be optimization effects, not limits of the architecture.

## 2. Target claims

The paper's claims, in the order they must be established. Each has a falsifier, and a falsified claim changes the paper, not the threshold.

| ID | Claim | Falsifier |
|---|---|---|
| C0 (revised) | For A₅, **at convergence**, the in-distribution frontier c(L, w) is set by the architecture (depth L, width w: d, heads, d_mlp), not by the training length T: positions ≥ c stay near 1/60 even when trained on. c may exceed 2^L, because a layer can compose k ≥ 2 blocks; c(L, w) ≤ k(w)^L. S₃ shows no such frontier (Z₂ is no longer in Phase 1; its evidence is the legacy runs). | Among runs that stop on the plateau rule, the median c for a fixed (L, w) differs by more than one position between two training lengths T > c; or A₅ at L ≤ 3 learns every trained position at T_train = 64. |
| C1 | Each competent A₅ checkpoint implements a short ordered block-composition program P (anchor-and-window, section 6.3), frozen before testing, that passes G10 **at its frontier positions** on aligned subspaces: held-out agreement ≥ 0.995, macro changed-case IIA ≥ 0.90, product-preserving specificity ≥ 0.95, true-minus-control gap ≥ 0.30. Interior positions get an a2 evidence class (section 6.2; proposed, pending agreement). | No program family passes G10 on two independent checkpoints (Q2-1). |
| C2 | P's coverage (anchor prefix + window) predicts the measured breaking length across seeds, depths and widths. P also predicts **which** inputs fail past the frontier and **what wrong answer** the model gives. | Predicted coverage misses the measured frontier, or P's error predictions are no better than the alternatives. |
| C3 | At least one failure predicted from a frozen P is registered in `experiment_log.jsonl` before the checkpoint is queried, then confirmed (G11). | The registered prediction fails. Report it either way. |
| C4 | Signature methods (Li, Guo & Andreas 2025) give the same label ("AA") to models whose programs, and therefore coverage, differ. | Signatures already separate every program family we find. Then drop C4. |
| C5 (Q3) | A model derived from P is exact on **all** inputs up to length N, with a checkable certificate. | No route reaches a certificate. |

The original C0 ("c(L) does not grow with training length or steps", with c(L) near 2^L) was not supported by the CPU validation (section 1). The revision is made after seeing those data. The 15 validation runs therefore do not count as evidence for or against the revised C0: it is preregistered before Phase 1 and decided only on new runs. Under "a falsified claim changes the paper, not the threshold", the thresholds stay as they were; the claim is narrowed, to convergence, and widened, to k-ary composition.

If k > 2, it also sharpens C4: Li et al.'s AA label assumes binary associative composition, so a model with k = 3 composition would get the same signature with different coverage.

Positioning against Li et al.: their models have more depth than the input needs (2¹² ≫ 100), their cutoffs track training length, and their evidence is signatures. Ours are too shallow for the input, the breaking length comes from the extracted program, the evidence is causal and exhaustive where feasible, and the program is compiled back into an exact model.

## 3. Governance

- `research/a2/experiment_plan.md` caps runs at 1,000 steps and forbids seed sweeps without approval. With Bartu's agreement, this plan is that approval for Phases 1 and 2. Record the decision as an entry in `research/a2/experiment_log.jsonl`.
- Keep a2's evidence standards unchanged: preregistered predictions, IIA on changed cases with explicit denominators, matched random and shuffled controls, append-only log, hashes for every checkpoint and alignment. They apply to the `q2-q3` experiments too, so whole-vector patches count as diagnostics (section 6.2).
- `q2q3-validation-cpu-001` used 100k steps and 3 seeds per cell, past a2's 1,000-step and single-seed limits, while Bartu's sign-off was pending. Record his approval or objection in the log.
- Work happens on the `q2-q3` branch, which starts empty. Code is copied in from `bartu-experiment` only when a phase needs it, into the layout in section 11. Paths in this plan such as `groups.py` or `a2calibration/group_prefix.py` refer to their `bartu-experiment` location until they have been moved.
- The `begum-dev` program-extraction result (Hillis–Steele, IIA 0.972 on the a2 checkpoint) is not in this repository. If that branch exists somewhere, push it; otherwise treat the result as never run.

## 4. Phase 0: GPU infrastructure (week 1)

**Status (2026-12-21).** Implemented on `q2-q3` in `src/gwp/` with 41 passing tests on CPU and MPS. The two CUDA tests and the A100 benchmark still need a CUDA machine (README, "Phase 0 on an A100 machine"). With default flags, CPU training is bit-identical to `bartu-experiment`'s `groups.py`.

| Task | Status |
|---|---|
| 0.1 Device support | Done. CPU/MPS agreement tested locally; CPU/CUDA agreement is `test_cuda_run_matches_cpu_closely`, still to run. |
| 0.2 Determinism | Done. CUDA resume equivalence is `test_cuda_resume_is_exact`, still to run. |
| 0.3 Sweep launcher | Done. The 20-run smoke sweep completes and `--verify` reports the registry consistent. |
| 0.4 Benchmark | Done as code; the A100 measurement is still to run. It prices `configs/phase1.yaml` (1,830 runs since Z₂ was dropped). |
| 0.5 Stopping rule | Done. `--eval-every 1000 --patience 20000 --min-delta 0.001` on a fixed in-distribution set. |
| 0.6 Colab notebook | Done. `notebooks/colab_a100.ipynb` runs 0.1–0.4 on one A100 and Phase 1 in stages (`--filter`), with all artifacts on Google Drive. |

Open choice for Phase 1: with the cosine schedule, a run that stops on the plateau rule stops before its learning rate has decayed. `--schedule constant` avoids that mismatch. **Proposed after the validation run: constant.** Under cosine, 13 of 15 validation runs were still improving at the budget, so the plateau rule almost never fired, and the revised C0 needs runs that stop on it. `configs/phase1.yaml` still has cosine; change it once this is agreed.

| Task | Detail | Done when |
|---|---|---|
| 0.1 Device support | Add `--device` to `groups.py`, move the model, batches and RoPE caches to it. Keep the CPU path bit-identical. | Existing 19 tests pass; one A₅ L2 run gives matching per-position accuracy on CPU and GPU within sampling error. |
| 0.2 Determinism | Fix seeds, disable TF32 for evaluation, record `torch` and CUDA versions in each manifest. | Resume equivalence test passes on GPU. |
| 0.3 Sweep launcher | One config file (YAML) defines a grid. The launcher runs several small models per GPU as separate processes, skips finished runs, and writes a registry (name, config hash, checkpoint hash, status). | 20-run dry grid completes and the registry is consistent. |
| 0.4 Benchmark | Time 1k steps at T = 64 for L = 2 and L = 6; measure how many processes per A100 still scale. | GPU-hour estimate for Phase 1 is recorded before launching it. |
| 0.5 Stopping rule | Stop a run when accuracy on every trained position has not improved by more than 0.1 points over 20k steps, or at 200k steps. Log per-position accuracy on the training distribution every 1k steps. | Implemented and tested on a tiny run. |

## 5. Phase 1: a clean training grid (weeks 2–3)

Purpose: settle the revised C0 on converged runs and produce every checkpoint Phase 2 analyzes.

**Main grid.** Groups S₃, A₅, S₅. Depth L = 1–6. Fixed training length T_train ∈ {8, 16, 32, 64}, **no curriculum**. RoPE, d = 64, 4 heads, d_mlp = 512. 10 seeds. That is 3 × 6 × 4 × 10 = 720 runs. S₅ is added because it contains both a parity shortcut and A₅, which makes it the bridge to Li et al.

**Z₂ dropped (2026-12-21, before launch).** Z₂ was removed from the main and curriculum grids, which takes Phase 1 from 2,310 to 1,830 runs. S₃ remains the solvable contrast to A₅. Z₂ results in the paper come from the legacy runs only. Logged as an amendment to q2q3-phase1-001.

**Compute.** Phase 1 runs on an 88-vCPU Google Cloud VM, CPU only, with the scripts in `vm/` (environment, setup, a tmux launcher that starts the multi-day width runs first). A rough estimate from the CPU validation timings is 19–30 days if every run hits the 500k cap and 4–6 days at 100k steps per run; the benchmark on the VM replaces it before launch.

**Convergence.** The revised C0 is about converged runs, so Phase 1 must actually converge them:
- Constant learning rate after warm-up (section 4) and a budget of 500k steps instead of 200k. The plateau rule (patience 20k, min-delta 0.001) decides when to stop.
- Only runs that stop on the plateau rule count toward C0 and D1. Runs that hit the budget are reported separately as lower bounds. If more than 20% of the A₅ runs in a cell hit the budget, extend that cell from its checkpoints before D1.
- Before the full grid, run stage A (30 runs) and check that budget is no longer the usual stop reason.
- Re-price the grid with the benchmark at the new budget before launch.

**Controls.**
- Curriculum that must finish: same settings, but the run only counts if `Tcur` reaches T_train. This checks whether the curriculum changes which program is learned (Li et al. found it did not).
- Width: d_mlp ∈ {128, 512, 2048, 4096} and d ∈ {64, 128} at L = 2, 3 for A₅. Legacy `A5_L2_d128` reached `break99 = 5` > 2², and validation A₅ L2 T8 seed 0 reached 6 at the default width, so a layer can compose more than two blocks. These runs measure k(w), and are now central rather than a control.
- Heads: H ∈ {1, 2, 4, 8} at A₅ L = 2, T_train = 16, with d fixed. If composition is k-ary through separate heads, c should grow with H. If it grows only with d_mlp, the limit is the MLP's composition step.
- Positional encoding: learned and none, A₅ L = 2, 3.

**Measurements per run.** Per-position accuracy inside the training length (trained positions) and beyond it (untrained), the measured frontier c_hat, training curves per position, and the final checkpoint.

**Predictions to register before launch.**
- A₅ (revised C0): among runs that stop on the plateau rule, the median c_hat(L, w) is the same, within one position, for every T_train > c_hat, and positions in [c_hat, T_train) stay near 1/60 in-distribution. At the default width, c_hat(L) ≥ 2^L, and it may exceed 2^L for some seeds.
- A₅ arity: c_hat grows with d_mlp and/or H at fixed L. For each run, record the smallest k with c_hat ≤ k^L.
- Seed spread: report the full distribution of c_hat per cell, not only the median. The validation runs gave 3 to 6 within a single cell.
- S₃: c_hat(L) exceeds 2^L at small L (legacy: 4 at L1, 8 at L2).
- S₅: parity is learned at every trained position; the state frontier resembles A₅'s.

**Decision point D1 (end of week 3).** Decided on converged runs only. The validation run already took out the original C0 ("c near 2^L"), which was the old D1's pivot condition.
- **Revised C0 holds, c = 2^L at the default width** → proceed as planned; the binary Hillis–Steele grammar is the main hypothesis.
- **Revised C0 holds, c > 2^L for some widths or seeds** → the k-ary program is the main object. Phase 2 tests the K2/K3 anchor programs on these runs first (section 6.4), alongside the width and head runs. C2 becomes "k(w)^L predicts c". This is the outcome the validation points to.
- **Revised C0 fails: c depends on T_train or keeps rising with steps** → the frontier is a learnability limit, not an architectural one. Q1 is reported as an optimization finding: models fail well below what Merrill–Sabharwal's expressivity bound allows. The paper rests on C1–C3 and C5 on the checkpoints that exist.

## 6. Phase 2: conclude Q2, combining both branches

Q2 is concluded from two bodies of work:
- **Bartu's `research/a2`** (`bartu-experiment`) contributes:
  - the standard of evidence: G9–G11, the evidence classes, data partitions and stopping rules in `docs/a2/experiment_plan.md`;
  - a calibrated intervention pipeline (G3/G4);
  - the preregistered hypothesis set (`theory_and_predictions.md`);
  - one registered checkpoint (G8) with a G9 result;
  - the legacy analyses of L2–L4 models.
- **Begüm's `q2-q3`** contributes:
  - the `gwp` package and the validation checkpoints;
  - the anchor result on `A5_L2_T8_s0`;
  - the grammar and patching tools.

The combined reading is in [docs/evidence_synthesis.md](docs/evidence_synthesis.md).

### 6.1 What "Q2 concluded" means

Q2 is concluded when all five conditions below are decided, each one passed or reported as failed. Proposed for Begüm and Bartu to agree on:

| ID | Condition | Gate / claim |
|---|---|---|
| Q2-1 | For each program family found, a frozen program reaches a2's **strong approximate abstraction** at its frontier positions on at least two independently trained checkpoints. Requirements: held-out agreement ≥ 0.995, macro changed-case IIA ≥ 0.90 on aligned subspaces, product-preserving specificity ≥ 0.95, true minus matched controls ≥ 0.30, two fixed batches agree. Interior positions get an a2 evidence class (exact, strong approximate, behavioral hypothesis, or rejected). | G10, C1 |
| Q2-2 | The frozen program's coverage equals the measured frontier on every analysed checkpoint. Its behavior past the frontier (error values, above-chance accuracy) is either predicted or listed as unexplained. | C2 |
| Q2-3 | At least one failure, or one success past the frontier, is derived from a frozen program, registered, and then tested without the checkpoint having been queried. | G11, C3 |
| Q2-4 | The Li et al. signature methods are run on the same checkpoints, and their labels are compared with the programs. | C4 |
| Q2-5 | The distribution of program families across seeds and depths is reported. Minimal version: the checkpoints listed in 6.4. Full version: Phase 1. | Weak vs. strong universality |

Without GPUs, the existing checkpoints can decide:
- Q2-1 for the Hillis–Steele family (K1 and K4) and for the L = 3 anchor family (two of K3);
- Q2-2 to Q2-4;
- the minimal Q2-5.

The L = 2 anchor family has only one such checkpoint (K2), so its second comes from Phase 1. Phase 1 also turns the seed and depth distribution into the main figure.

### 6.2 One standard of evidence for both branches

- **a2's rules apply to all Q2 work**, including the `q2q3-*` experiments:
  - register before querying;
  - report changed-case denominators;
  - use matched random and shuffled controls;
  - no candidate revision on held-out results without a new candidate ID and a new untouched partition;
  - append-only log.
- **Whole-vector patches are diagnostics.**
  - G9 reports whole-residual transplantation only as a diagnostic.
  - `q2q3-kary-iia-001` and `q2q3-kary-program-001` patched the whole layer-1 output vector at a position, so they are diagnostic-level evidence.
  - G10 requires interventions on aligned subspaces, fitted on a discovery or alignment split and tested on a causal split.
- **Partitions:** a2's Stage 9 scheme (factorization-hashed discovery / alignment / causal / reserved splits). The a2 checkpoint's **reserved split is still untouched** and is used once, for the frozen confirmation of its revised route.
- **Frontier versus interior positions.** At the frontier, coverage binds and the validation checkpoint's program was exact. Inside the frontier the model can read redundant, overlapping sources (`q2q3-kary-program-001`).
  - Proposed: C1 is scored at frontier positions.
  - Interior positions get an a2 evidence class, without a pass/fail claim.
  - Alternative: add redundant reads to the grammar as a new candidate ID.
- **Compute policy.**
  - a2 requires approval for any run over 1,000 steps, any multi-seed run, and any exhaustive A₅ length-4 evaluation. `q2q3-validation-cpu-001` exceeded the first two while Bartu's sign-off was pending; record the approval or objection.
  - The CPU steps in 6.5 need no new training. The exhaustive length-4 checks in G10 need approval.

### 6.3 Hypotheses and grammar

Bartu's registered hypotheses (`theory_and_predictions.md`) remain the hypothesis set:

| Hypothesis | Meaning | Status from the combined evidence |
|---|---|---|
| H0 | No compact abstraction exists | Not supported at the frontier (L2 T8 s0) |
| H-SCAN | Ordered Hillis–Steele | Consistent with the a2 checkpoint (G9) and the legacy L2 model; rejected for the legacy L3/L4 models and L2 T8 s0 |
| H-BLOCK | Irregular block-prefix: anchors and unequal blocks | Fits every checkpoint where the frontier mechanism is identified (synthesis section 4) |
| H-A5 | Ordered, bounded-coverage composition | Umbrella for H-SCAN and H-BLOCK |
| H-Z2, H-S3, H-POS | Counting, solvable-group shortcut, positional shortcut | H-Z2 supported by legacy analyses. H-S3: the sign/rotation split holds on all three K5 seeds; the PSC program is a behavioral hypothesis on s1 (section 6.8). H-POS untested |

The grammar used to write candidates is **anchor-and-window**, the formal version of H-BLOCK. It is built on `reference.py` (`window_holdings`, `binary_prefix_routes`, `check_route`, `kary_scan`):
- At the last layer, the output at t is P(j) · W(j+1..t).
- P(j) is a prefix held at an anchor j, built by earlier layers.
- W is a window held at t.
- Multi-layer programs chain anchors.
- Coverage is the anchor's prefix length plus the window length.
- Hillis–Steele is a special case: at L = 2 its anchor is [0,1] and its window has length 2.

Extra variables, each added as a new candidate ID only when discovery data require it: a parity quotient (S₃, S₅) and a coset value (section 6.6, errors).

### 6.4 Checkpoints for Q2

| ID | Checkpoint | Owner | Frontier | Known | Next |
|---|---|---|---|---|---|
| K1 | a2 `A5_L2_d64_T64_s0` (curriculum to length 5; SHA-256 `59d44cc1…`) | Bartu | 4 (position 4 at 19.5%) | G8; G9 (reproduced on `q2-q3`). Hillis–Steele route at t = 3: behavioral, localized in irrep 3 (IIA 0.89 / 0.88; random 0.006). One-hot G11 failed. Reserved split unused | Revised route registered from discovery data: Hillis–Steele frontier route at t = 3, pair at 1 · pair at 3 → G10 on the reserved split → G11 with the truncated-scan counterexample → the 38 length-3 errors and the 19.5% at position 4 |
| K2 | `A5_L2_T8_s0` (fixed length, 100k steps) | Begüm | 6 | **G10 strong at t = 5** (ridge rank 32; irrep 3 rank 9). **G11 met** (route selection). Interior positions are redundant | Fit aligned subspaces for A(2) and A(5) on a discovery split → G10 at t = 5 with product-preserving specificity → G11 (6.6) |
| K3 | `A5_L3_T8_s0`, `s2` (c_in 8) and `A5_L3_T16_s0..s2` (c_in 5–6) | Begüm | 5–8 | s2: pure Hillis–Steele. s0: anchor [0,3] + window [4,7]. T16 s0/s1: the legacy anchor [0,3] + [4,6]. G10: routes behaviorally confirmed for T8 s0/s2 (IIA 1.00); anchors localize but windows do not | Discovery (probes, attention, dependency) → register the anchor program → G10 at frontier positions. This re-tests the legacy L3 finding on saved checkpoints |
| K4 | `A5_L2_T16_s0..s2`, `A5_L2_T8_s1`, `s2` | Begüm | 3–4 | T16 s1: Hillis–Steele route behaviorally confirmed (IIA 0.97 / 0.92), not localized. T16 s0: three pairs at t = 5 (partly learned). T8 s2, T16 s2: redundant reads | Second checkpoint for the Hillis–Steele family next to K1; second program family for C4 |
| K5 | `S3_L2_T16_s0..s2` (c_in 12–16) | Begüm | 12, 16, 12 | Section 6.8. Every seed splits sign from rotation (one layer-1 counting head carries the sign, one broad layer-2 head the rotation). s1: PSC with reference k = 2, localized behavioral hypothesis (class-mean IIA 0.61–0.79, random ≤ 0.01; specificity and double patch below G10). s0, s2: exact reflection count in layer 1, rotation variable not identified | Section 6.8 steps |
| P1 | Phase 1 checkpoints | Both | — | — | Confirmation set: programs frozen on K1–K4 are tested on fresh seeds, depths and widths without revision |

Pairs for Q2-1:
- **Hillis–Steele family:** K1 and K4 (s2).
- **Anchor family at L = 2:** K2, plus a second L2 checkpoint with c > 4 from Phase 1.
- **Anchor family at L = 3:** two of K3.

### 6.5 Work sequence

**2a: CPU, now; no training needed.**
1. **Agree 6.1–6.3** (exit criteria, standard, scoring at frontier positions); log the decision.
2. **Move the a2 tooling over** (section 11): `a5_residual_experiment.py` becomes `analysis/iia.py` and `partition.py`, with its test; the a2 checkpoint goes into `artifacts/`. Check that G9 reproduces byte-for-byte on `q2-q3`.
3. **K1:** register the revised route from discovery and alignment data only, then G10 on the reserved split (Bartu leads; it is his pipeline and partition).
4. **K2:** aligned-subspace G10 at t = 5.
5. **K3:** discovery, registration, then frontier-position G10.
6. **Signature baseline** (Q2-4) on K1–K4.
7. **Behavior past the frontier and errors** (6.6) on K1 and K2. **G11 registration** for the first program accepted under G10.
8. **Anchor grammar** in `reference.py`: multi-layer anchors and the coverage formula, with tests. It gives Phase 1 a quantitative prediction: c(L) ≤ c(L−1) + w.

**2b: with GPUs** (after D1).
9. Freeze the K1–K4 programs and test them unchanged on Phase 1 checkpoints (Q2-1's second checkpoints, Q2-5).
10. Exhaustive agreement at length 4 (and 5 if feasible) for every accepted program (approval needed under a2's policy).
11. Distribution across seeds and depths, width and head dependence of the window size, S₃/S₅ quotient programs.

### 6.6 Methods for each step

- **Signatures (Li et al.).** Prefix substitution patching (normalized logit difference), suffix and window deletion, per-layer state probes, parity probes (S₃, S₅), attention-offset maps. Label each model AA, PAA or neither.
- **Discovery (a2 Stage 9 sequence).**
  1. Accuracy and errors.
  2. Attention offsets, without assigning meaning.
  3. Probes for tokens, windows, prefixes and segments by position (`analysis/probes.py`).
  4. Token dependency (`analysis/dependency.py`).
  5. Whole-vector patching as a diagnostic (`analysis/patching.py`).
  6. Write the smallest anchor-and-window program consistent with the evidence.
  7. Freeze the program text, alignments and predictions.
  - Rule: predicates may be quantified only over positions inside the frontier, fixed in advance (lesson from `q2q3-kary-discovery-001`).
- **Reading the program from the weights.** QK circuits over relative offsets, to predict each head's offset without data. Project embeddings and MLP inputs and outputs onto A₅'s irreducible representations (dimensions 1, 3, 3, 4, 5), following Chughtai et al. Is a window product computed in irrep space? Compare the weight-derived program with the activation-derived one.
- **G10 (a2 Stage 10).**
  - Aligned subspaces, fitted on the alignment split, with the irrep subspace as a second, unfitted alignment.
  - Corruption families: single-token, product-preserving adjacent, product-changing adjacent, same suffix with a different omitted prefix, non-commuting order pairs.
  - Metrics reported unconditionally and with diagnostic filters.
  - Two fixed batches.
- **Past the frontier and errors.**
  - For anchor programs, the model's wrong answer should be the product of what it holds.
  - Test on every error, including K1's 38 length-3 errors.
  - The partial accuracy past the frontier (K1 position 4: 19.5%; K2 position 6: 21%) is far above 1/60. Measure it as a function of the omitted factor's conjugacy class and its A₄ coset. If the coset matters, add a coset variable as a new candidate ID.
  - Compare programs by held-out log-likelihood of the model's outputs: Hillis–Steele, anchor-and-window, k-ary scans, sequential, fixed trailing window, and the AA signature model.
- **G11 (a2 Stage 11).**
  1. Find the bottleneck.
  2. Derive the failure condition.
  3. Generate inputs without querying the checkpoint.
  4. Register.
  5. Evaluate.
  6. Check the failure follows the predicted route.
  - For anchor programs, also register **successes past the frontier**: inputs whose omitted product is the identity, or lies in a tolerated coset. No generic story predicts those.
- **Component map (optional).** Resample-ablate single heads and neurons and assign each to a variable of the program. ACDC or edge-level claims only after G5 passes on Tracr.

### 6.7 Status log

**2.0, validation checkpoint K2 (2026-12-21).** Log entries `q2q3-kary-discovery-001`, `q2q3-kary-iia-001`, `q2q3-kary-program-001`.
- **Discovery:** under the registered rule the result was "other". The rule also covered the last trained position, where the model behaves differently.
- **Causal test of the two-triples program at t = 5:** supported. IIA 0.97 and 0.996, control 0.016. Unread positions unchanged ≥ 0.97. The three-pairs alternative scores 0.00.
- **Full program for t = 0..5:** rejected, 8 of 24 tests. Positions 0, 1, 2 and 5 pass, which replicates t = 5. Positions 3 and 4 fail because layer 2 reads redundant, overlapping sources.
- All of this is whole-vector, i.e. diagnostic-level under 6.2.
- `A5_L2_T16_s0` looks like three pairs: one layer-2 head reads offset 4 at t = 5. It is only partly learned.

**Phase 2a, steps 2–8 (2026-12-21).** Full results are in [docs/evidence_synthesis.md](docs/evidence_synthesis.md) section 8. Every test was registered before it ran, except one process error, which is noted in the log.
- **Step 2 done.** Bartu's G9 module and K1 are on `q2-q3`, and G9 reproduces number for number.
- **K2 meets G10** at its frontier position under three alignments: a ridge subspace (rank 32) and the irrep-3 subspace (rank 9), with the irrep run twice. It also **meets G11**: past the frontier it chooses between its program's two routes by content (0.98 against controls of 0.21).
- **K1:** the Hillis–Steele route is localized in its irrep-3 subspace (IIA 0.89 / 0.88 against random 0.006) but misses the 0.90 IIA threshold and the double patch, so it stays a behavioral hypothesis.
- **K3/K4:**
  - the 3-layer models show both program families;
  - L3 T16 s0 and s1 repeat the legacy 3-layer anchor program;
  - anchor variables localize, window variables do not;
  - 5 of 13 proposed routes are wrong because the model reads redundant sources.
- **Descriptive:**
  - coverage matches the frontier within one position on 13 of 13 checkpoints;
  - Li et al. signatures label Hillis–Steele and anchor programs identically (C4);
  - the product's irrep follows the initialization seed (weak universality).
- **Falsified:**
  - dropped-factor (one-hot) G11 predictions on K1 and K2;
  - the irrep-3 and per-checkpoint irrep predictions (1 of 5 each);
  - the standard-representation alignment.

Next steps:
1. A Tracr transfer check of the new patching and subspace code. Bartu's G4 rule requires it when the pipeline changes, so the G10 passes are provisional until it runs (needs the Tracr environment).
2. Window-variable alignments for K3, so the anchor family gets its second checkpoint without waiting for Phase 1.
3. A head and neuron component map for K2 and K1 (section 6.6); ACDC only after G5.
4. Register irrep alignment, route selection and coverage-predicts-frontier for Phase 1.

**Q2 exit.** Section 6.1 conditions Q2-1 to Q2-5 decided, with a figure for each. If Q2-1 holds for only one family, report it as such. Q2-2 (coverage equals frontier across checkpoints) and Q2-5 can still carry the Q2 part of the paper.

### 6.8 S₃ programs (K5)

Started 2026-12-21. Everything below runs on CPU from the three saved K5 checkpoints; no training. Log entries `q2q3-s3-*` in `docs/a2/experiment_log.jsonl`.

**Candidate program: parity, then signed count (PSC).** S₃ = Z₃ ⋊ Z₂. Write each token as rᵃs_kᵇ (r the 3-cycle, s_k one of the three reflections, k = 0, 1, 2). Then

  x₀⋯xₜ = r^{Rₜ} s_k^{Pₜ},  Pₜ = Σ bᵢ mod 2,  Rₜ = Σ cᵢ mod 3,  cᵢ = (−1)^{P₍ᵢ₋₁₎} aᵢ.

Layer 1 finds the parity before i and signs the token's rotation (cᵢ). Layer 2 counts cᵢ mod 3 and bᵢ mod 2. Both sums are order-free, so the length limit is counting precision, not 2^L. The rotation coordinate, and so cᵢ, depends on k. The interventions tell the three apart.

**Tooling (all on `q2-q3`):**
- `src/gwp/s3.py`: coordinates for each k, PSC variables, the high-level program's expected output after patching any variable (c, (c, b), b, parity before i, the sign read out at t, the rotation at t), value-preserving sources, and two answer-preserving shuffles. The class shuffle keeps every count for every k; the k-shuffle keeps the counts only for reference k. Tests: `tests/test_s3.py`, 17 tests, including exhaustive agreement at length 4.
- `scripts/s3_discover.py`: exploratory probes (linear and MLP), attention structure and offsets, interval probes, sign-only token dependency, parity-gated attention, single-head ablations, per-head probes.
- `scripts/s3_g10.py`: G10 for counting programs. It uses the alignment and controls of `g10_causal_rank.py` and the decision rule of `g10_frontier.py`, with gwp.s3 as the high-level model. Alignment is `ridge` (decoder side) or `class_means` (encoder side), with the rank chosen causally.
- `scripts/s3_behavior.py`: shuffle tests at the final position against a matched control.
- `gwp.calibration.tracr_torch.compile_psc`: PSC compiled with Tracr (9 layers; exact on all 46,656 length-6 inputs). It patches Tracr's value-set inference, which otherwise allows only 1/n means.

**Results so far:**
- **Calibration** (`q2q3-s3-tracr-calibration-001`, ridge): all five expectations hold. The true sites are strong (IIA 1.000). The wrong reference (k = 1, 2), the wrong site and a parity site with extra readers all drop to IIA 0.20–0.35. The decoding-based rank rule picks rank 1 for c and fails, so the causal rank rule is required.
- **Discovery** (`q2q3-s3-discovery-001` and `-002`, exploratory):
  - All seeds keep the sign in 0.995–1.000 of errors through t = 16. Accuracy decays gradually past the frontier, with no coverage cutoff. No suffix window longer than one token is linearly decodable after layer 1, so no interval program applies.
  - Head ablations show one wiring in every seed. One uniform layer-1 head counts reflections; ablating it puts the sign at chance. One broad layer-2 head carries the rotation; ablating it leaves the sign intact and puts the rotation at chance.
  - **s1 (frontier 16):** c with k = 2 is linearly decodable after layer 1 at every position (0.99–1.00); k = 0 and k = 1 reach only 0.81–0.98. The sign becomes decodable after layer-2 attention.
  - **s0, s2 (frontier 12):** layer 1 holds the exact reflection count (linear probe ≥ 0.996). Parity and cᵏ are decodable only by an MLP probe (0.95–0.99), including after LayerNorm and in the layer-2 values. Layer-2 attention is not gated by key parity. The rotation needs the local layer-1 heads (offsets 1–2) as well as the broad layer-2 head. Which per-position variable the broad head averages is open.
- **s1 G10, ridge** (`q2q3-s3-k5s1-psc-001`): **failed.**
  - Ridge-aligned patches of c and of the readout sign have no effect (IIA ≤ 0.001). Whole-vector patches at the same sites move outputs as PSC predicts in 0.65–0.95 of changed cases.
  - Shuffles: the class shuffle disturbs the output less than the matched control (TV 0.0022 vs 0.0049 at length 16; 0.037 vs 0.060 at 17), and the k = 2 shuffle is the least disruptive of the three. Both effects are smaller than registered. Verdict: behavioral hypothesis.
- **s1 G10, class means** (`q2q3-s3-class-mean-alignment-002`): every registered prediction held.
  - Calibration: the true sites are strong; all four wrong cases drop to IIA 0.20–0.32.
  - **c with k = 2 is localized.** A rank-2 subspace at positions 5, 7 and 10 gives IIA 0.61–0.79 on outputs 2–10 positions later. Random rank-2 subspaces reach ≤ 0.011.
  - **The reference is identified.** k = 0 and k = 1 give 0.18–0.31, at most 1/2.4 of k = 2.
  - **Not strong.** IIA < 0.90, specificity 0.85–0.92 (< 0.95), and the three-site double patch is 0.48–0.51. Whole-vector patches at the same sites reach 0.71–0.93.
  - Verdict: a localized behavioral hypothesis. This is the strongest S₃ extraction so far.

**Diagnosis (2026-12-21, `q2q3-s3-discovery-003`).**
- The s1 gap is alignment quality. The rank-2 class-mean span holds c only partly (0.92–0.94, against 1.00 for the full vector). Specificity failures are rotation changes, not sign flips, and neither the previous position's c nor the running rotation is in the span.
- In s0 and s2 the per-position c is absent. Their programs are therefore tested in the variables they do store linearly: the reflection count Nᵢ and the token.

**Being run now (registered before running):**
- **(a) DAS alignment for s1.** Alignment `das`: an orthonormal basis trained by gradient descent so that the projected interchange gives the program's output, at causally chosen ranks 1–8. Calibrated on the Tracr PSC model first. Controls: random projectors, plus DAS trained for the wrong reference reflection (k = 0, 1), which has the same capacity as the true DAS but the wrong labels.
- **(b) Count-token test for s0 and s2.** Variable kind `N`: patching Nᵢ at position i re-signs that position's rotation with the parity of the source count, (−1)^{N^src_i − b_i} aᵢ. If i = t, it also sets the output's sign (variant `parity_at_t`). Prediction: outputs at t > i change only when aᵢ ≠ 0 and the parity of the count changes. Alignment: class means, then DAS.

**DAS and count-token (`q2q3-s3-das-and-count-003`).** All four predictions held.
- **s1, DAS (k = 2):** macro IIA 0.87–0.88, random ≤ 0.07. DAS of the same capacity under the wrong k reaches only 0.30–0.34.
  - c@10 meets every per-variable criterion (IIA 0.92–0.93, specificity 0.98).
  - c@5 misses on specificity (0.92), and the three-site double patch is 0.65–0.69, so G10 is not met.
  - DAS calibration (`q2q3-tracr-das-calibration-001`): on the Tracr Hillis–Steele S₃ model the true route is strong and the wrong route is rejected. A₅ failed because the registered rank grid stopped at 8, while the 60-valued pair needs up to 59. So DAS is calibrated for S₃ interval variables, but still not on the compiled counting program.
- **s0, s2, count-token program:** rejected (IIA ≤ 0.14).

**Redundancy finding (`q2q3-s3-discovery-005`).**
- Seed 1 keeps each token's rotation at its own position: patching position i alone transfers it 0.99 of the time.
- Seeds 0 and 2 spread it over positions i..i+5 after layer 1: 0.20–0.24 for one position, 0.61–0.67 for four.
- This explains why every single-position test failed on them.

**Being run now (2026-12-22):**
- **(c) Multi-position variable for s0 and s2.** A variable may list several sites (`sites`: positions i..i+3), with one subspace per site, all patched together from the same source. Alignments: class means and DAS, with the per-site rank chosen causally. Two variables compete:
  - `c`: the signed contribution is replaced;
  - `a`: the token's rotation is replaced and re-signed with the base's parity, which fits a model that copies raw tokens forward and signs them later.
  - Controls: random subspaces at the same sites and ranks, and wrong-reference DAS.
- **(d) DAS calibration on the Tracr Hillis–Steele S₃ model.** It has lookup MLPs only. Expectations: the true route is strong and the wrong route is not, as for ridge in `q2q3-tracr-calibration-001`.

**Next steps, in order:**
1. **s1, close the gap to G10:**
   - Break the specificity failures down by which prefix feature the value-preserving source changed (reflection count, parity, earlier tokens), to name what else the c subspace carries.
   - Add that feature as a variable and re-test the double patch.
   - Add the sign readout (the parity counted in layer 2, at `resid_mid1`); the ridge version was null.
   - Each step is registered on fresh seeds.
2. **s0, s2 discovery** of the variable the broad layer-2 head averages:
   - an MLP-1 neuron map conditioned on (token, reflection count);
   - head-output patching with sources that change only aᵢ or only the count;
   - DAS (a learned rotation, trained for IIA on a discovery split, with matched random-subspace and shuffled-label controls) for c and for (count, token). It is registered only if the plain alignments fail.
3. **Second S₃ checkpoint for the PSC family.** s1 is the only K5 model with a linear c. Phase 1 trains S₃ at L = 1–6 with 10 seeds. Freeze the PSC program and tools before Phase 1, then test unchanged on fresh S₃ checkpoints.
4. **Phase 1 predictions to register** (before launch):
   - the S₃ frontier is flat in depth for L ≥ 2;
   - L = 1 stays near its legacy frontier of 4, since one layer cannot both sign and count;
   - every S₃ model with frontier ≥ 8 has a uniform layer-1 counting head whose ablation puts the sign at chance.
   - A width and head-count test for S₃ needs S₃ rows added to the Phase 1 width/heads grid (currently A₅ only). That is a grid change, so Bartu must agree to it first.
5. Q3 hook: PSC compiles exactly (Tracr, above). For S₃, exactness at all lengths is limited only by counting precision, which makes it the natural group for Q3's "exact at constant depth" claim.

## 7. Phase 3: start Q3 (weeks 7–14, overlapping Phase 2)

**Superseded by [Q3_PLAN.md](Q3_PLAN.md)** (2026-12-21) once agreed: Q3 starts on K2 now, without waiting for Phase 1. The routes below remain as background.

What exactness can mean. A₅'s word problem is NC¹-complete (Barrington 1989), and log-precision fixed-depth transformers lie in TC⁰ (Merrill & Sabharwal 2023). So unless TC⁰ = NC¹, no fixed-depth model is exact on A₅ for **all** lengths. The A₅ target is therefore "exact on every input up to length N, at depth ⌈log₂ N⌉". For S₃ and Z₂, exactness at constant depth for all lengths is possible in principle, limited by attention precision at long lengths.

Routes, in order of risk:

| Route | What | Exit |
|---|---|---|
| 3a Compile | Compile the program family found in Phase 2 into weights. First with Tracr, where the composition step is a categorical lookup over 60 × 60 pairs, or 60^k tuples for a k-ary step. Then hand-set weights in our own architecture (`model.py`, RoPE, LayerNorm), so the exact model has the learned model's shape. | Compiled model exact on every input up to its coverage, checked exhaustively. |
| 3b Repair | Use the Phase 2 alignments to replace the learned composition with an exact one: decode the interval product from its subspace and write back a clean encoding. Chughtai et al. found that replacing neurons with exact representation matrices lowered loss. | Repaired checkpoint has no errors on the exhaustive domain, including the 38 length-3 errors. |
| 3c Train to exact | Depth ⌈log₂ T⌉ with a curriculum that must finish; auxiliary losses supervising the intervals of P; a looped (weight-shared) transformer whose number of iterations grows with length; intermediate tasks that steer the mechanism (Li et al., Sec. 5.3). | A trained model with no errors on the exhaustive domain. |
| 3d Certify | Two levels. (i) Bounded: exhaustive checking up to length 5 for A₅. (ii) Structural, using P as the induction invariant. Verify each composition step exactly on its finite input set (all 3,600 ordered pairs, or all 216,000 triples if k = 3, with a logit margin). Bound attention so it selects the right source for every length ≤ N, with interval or bound-propagation arithmetic through LayerNorm. Together these imply exactness on all inputs up to N. | A certificate that an independent checker reruns. |

3a can start as soon as one program family passes G10 (Phase 2a). An anchor-and-window program needs one prefix broadcast and one window lookup per stage, so it is a natural first compile target. 3b needs the G10 alignments. 3d(ii) is the most novel piece and the riskiest; start a design note early.

## 8. Timeline

| Weeks | Work | Decision |
|---|---|---|
| 1 | Phase 0; CPU validation (done 2026-12-21) | GPU estimate recorded; original C0 not supported |
| Until a GPU is available | Phase 2a (section 6.5, steps 1–8) on K1–K4 (CPU) | First program at G10; first G11 registration |
| 2–3 | Phase 1 grid, converged runs | D1: which of the three revised outcomes |
| 3–6 | Phase 2b: frozen K1–K4 programs tested on Phase 1 checkpoints; exhaustive length 4 | D2: Q2-1 decided for each family |
| 6–9 | Distribution across seeds and depths; width and head dependence; S₃ and S₅ | Q2 concluded (Q2-1 to Q2-5) |
| 7–10 | 3a compile, 3b repair | First exact model |
| 10–14 | 3c, 3d | Certificate, or a reported limit |

## 9. Risks

| Risk | Effect | Response |
|---|---|---|
| A₅ learns past 2^L in-distribution | Original C0 gone (already seen in the validation run, one of six seeds) | C0 restated; anchor-and-window coverage (section 6.3) replaces 2^L; the width and head runs are central |
| The frontier is a learnability limit: c depends on T_train or on steps even at the plateau | Revised C0 gone; Q1 no longer about expressivity | Report it as an optimization finding; Q2 and Q3 continue on the checkpoints that exist (D1, third outcome) |
| Runs still fail to converge under the 500k budget | D1 cannot be decided | Extend from checkpoints; drop T_train = 64 cells if they stay budget-limited and say so |
| Interior positions use redundant, overlapping reads that no tiling grammar describes (seen at t = 3, 4 of the validation checkpoint) | Full-program G10 fails even when the frontier mechanism is exact | Preregister C1 at frontier positions, where coverage binds, and report interior positions as behavioural agreement; or add redundant reads to the grammar |
| Aligned-subspace G10 fails where whole-vector diagnostics passed (K2) | The frontier result is only diagnostic | Report it as an a2 "behavioral hypothesis"; try the irrep subspace as the unfitted alignment; Q2-2 (coverage equals frontier) does not depend on it |
| The legacy L3/L4 anchor finding does not reproduce on K3 | The cross-depth pattern loses half its support | Report it; the pattern then rests on L2 alone, and Phase 1 decides |
| Programs differ across seeds and few pass G10 | C1 weak | Report the distribution; C0 and C2 can carry the paper |
| Probes find intervals that interventions reject | Discovery is misleading | Already expected: G10 decides, probes only propose |
| Exhaustive checks become too expensive past length 5 | Bounded verification stops at 5 | Rely on the structural certificate (3d ii) |
| Overlap with D-RASP decompilation work | Novelty questioned | Our models do not length-generalize, and the failure is the object of study |

## 10. First two weeks, concretely

1. Agree this plan, including the revised C0 and the constant schedule, with Bartu; log the decision.
2. ~~Begüm opens a branch for Phase 0.~~ Done (`q2-q3`).
3. ~~Implement 0.1–0.5 with tests.~~ Done. The A100 benchmark is still to run, at the 500k budget.
4. ~~CPU validation of C0.~~ Done: not supported (section 1).
5. ~~Section 2.0 on the validation checkpoint; interval-program executor and route grammar with tests.~~ Done (section 6.7).
5a. Phase 2a, steps 1–8 of section 6.5: agree the Q2 exit criteria with Bartu, move the a2 IIA tooling and checkpoint, then K1 (Bartu), K2 and K3 (Begüm), signatures, errors, G11.
6. Update `configs/phase1.yaml` (constant schedule, 500k steps, head runs). Register the Phase 1 predictions in `experiment_log.jsonl`.
7. On the VM (`vm/README.md`): run the CPU benchmark, launch stage A, check convergence, then the full Phase 1 grid.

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
| `research/a2/runs/a5_l2_seed0/` (checkpoint K1, its partitions, alignments and G9 results) | `artifacts/a5_l2_seed0/`, registered by hash | Phase 2a step 2 |
| `expressivity-theory/a5_residual_experiment.py` and `research/a2/tests/test_a5_residual_experiment.py` | `src/gwp/analysis/iia.py`, `partition.py`, `tests/test_iia.py` | Phase 2a step 2; done when G9 reproduces byte-for-byte |
| `expressivity-theory/analyze_groups.py` | `attention.py` written fresh on `q2-q3`; head ablation goes to `src/gwp/analysis/ablation.py` | Component map (section 6.6), optional |
| `expressivity-theory/probe_segments.py`, `probe_prefix_by_pos.py`, `probe_competent.py` | one module, `src/gwp/analysis/probes.py` | Done: rewritten, with provenance noted in its docstring |
| `research/a2/src/a2calibration/tracr_calibration.py`, its test and `research/a2/configs/` | `src/gwp/calibration/`, `configs/calibration/` | When the pipeline changes enough to need recalibration, or Phase 3a |
| `expressivity-theory/iia_schedules.py`, `q2_a5_l2.py` | Read; their legacy L2–L4 results are cited in `docs/evidence_synthesis.md`. Merge only the block-prefix IIA if K3 needs it | Phase 2a step 5 |
| `modadd.py`, `majority.py` | `src/gwp/calibration/` if a positive control is needed | Only if needed |
| `q2_a5_l2.py`, `z2_counting.py`, `continue_q1.py` (replaced by `--resume`), `plot_q1.py`, `followup.sh`, `jobs_q1.txt`, `FOURIER_GUIDE.md`, `fourier_walkthrough.ipynb`, both READMEs, `runs/`, `runs.zip`, `__MACOSX/`, `some_small_notes.txt` | Stay on `bartu-experiment` | Not moved |
