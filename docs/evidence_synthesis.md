# Evidence so far, across both branches

Written 2026-12-21 for Begüm and Bartu. This document combines the results on `bartu-experiment` (legacy `expressivity-theory/` and the preregistered `research/a2/`) with the results on `q2-q3`. Nothing here is new data. It re-reads existing results side by side, and that reading has not been registered.

## 1. Sources and how much each counts

| Grade | Source | Checkpoints available? | Caveat |
|---|---|---|---|
| **R**: registered | `research/a2` gates G1–G9 (`docs/a2/experiment_log.jsonl`, entries `a2-*`) and the `q2q3-*` entries | Yes: the a2 checkpoint (`A5_L2_d64_T64_s0.pt`, SHA-256 `59d44cc1…`) and the 15 `validation_cpu` checkpoints | The a2 checkpoint was trained with a curriculum that only reached length 5. The validation checkpoints stopped at their step budget, mostly still improving. |
| **L**: legacy, exploratory | `expressivity-theory/runs/*.json` (29 training runs and their analysis files) | No. `runs/` and `runs.zip` hold JSON only, so nothing can be re-tested | Curriculum-confounded: every A₅ run has break99 ≤ Tcur_final − 1. Analyses were not preregistered. |
| **D**: descriptive | Probe and attention tables in `q2q3-kary-discovery-001` | Yes | Proposes hypotheses only |

Terms: **break99** (legacy) and **c_in** (`q2-q3`) are the same number. It is how many leading positions have accuracy ≥ 0.99, i.e. the longest prefix the model gets right. **Coverage** is how many leading positions a program can compute.

## 2. Methods that have been validated

- **The intervention pipeline works on models with known variables (R, G3/G4).**
  - On two Tracr-compiled programs, changed-case IIA is 1.0 for every eligible variable.
  - Matched random subspaces score 0.00–0.03 and shuffled alignments about 0.50, so the true alignment exceeds both controls by at least 0.50.
  - Fresh-process runs are byte-identical.
- **The Fourier analysis works on a known case (L).** A modular-addition model reproduces the Nanda et al. picture:
  - key frequencies 4, 10 and 26;
  - restricted loss 0.066 against excluded loss 20.7;
  - clock and pizza forms fit about equally (R² 0.68 and 0.61).
- **Majority is a positive control for length generalization (L).** A 2-layer model trained to length 64 scores 0.968 at length 256.
- **Training is reproducible.**
  - G6/G7 (R): exact resume equivalence.
  - On `q2-q3`: CPU training is bit-identical to `bartu-experiment`.

## 3. Q1: where does it break?

| Group | L = 1 | L = 2 | L = 3 | L = 4 | Source |
|---|---|---|---|---|---|
| A₅, curriculum, 4k + 6k steps | 2 | 3–4 (d = 128: 5) | 4 → 7 | 5 → 8 | L |
| A₅, fixed T = 8, 100k steps | — | 3, 4, **6** | 7, 8, 8 | — | R (`q2q3-validation-cpu-001`) |
| A₅, fixed T = 16, 100k steps | — | 4, 4, 4 | 5, 6, 6 | — | R |
| 2^L | 2 | 4 | 8 | 16 | |
| S₃ | 4 | 7–8 (fixed T = 16: 12–16) | 11–13 | 11–15 | L, R |
| Z₂ | 24–38 | 52 | 38–48 | 39–54 | L |

Readings:
- **A₅ stays below 2^L at L ≥ 3 and can exceed it at L = 2.** Legacy L = 4 reaches 8 where 2^L is 16. One fixed-length L = 2 seed reaches 6 where 2^L is 4. Depth matters, but 2^L does not describe the trained frontier in either direction.
- **S₃ exceeds 2^L at every depth.** This fits a solvable-group shortcut (Bartu's H-S3). On the three K5 models (Q2_Q3_PLAN.md 6.8):
  - all three split sign from rotation, with one counting head for the sign and one broad layer-2 head for the rotation;
  - s1 runs parity-then-signed-count with reference reflection k = 2, localized at IIA 0.61–0.79 against random ≤ 0.01, but below G10;
  - in s0 and s2 the rotation variable is not yet identified.
- **Z₂ uses counting (L).** That is Bartu's H-Z2:
  - shuffling the prefix preserves the model's predictions (≥ 0.92 up to length 60);
  - the count is linearly decodable (R² 0.97–1.00).
  - Even so, no Z₂ model extrapolates past its training length (chance at 64 and beyond), and L = 1 fails in-distribution after 24–38 positions.

## 4. Q2: which program? Every A₅ checkpoint analysed so far

| Checkpoint | Frontier | Program found | Coverage of that program | Evidence |
|---|---|---|---|---|
| Legacy `A5_L2_d64_T64_s0` (curriculum) | 4 | Hillis–Steele: pairs at layer 1, layer 2 reads offset 2 | 4 | L. Exhaustive agreement with the program at lengths 1–3 is 1.0; whole-residual IIA 0.89–0.95, with the predicted changed positions |
| a2 `A5_L2_d64_T64_s0` (curriculum, retrained) | 4 (position 4 at 19.5%) | Consistent with Hillis–Steele: position 2 does not read position 1 | 4 | R (G9). 0 of 3,540 patches at position 1 changed position 2. The state-localization gate failed: matched-control gap 0.077 |
| Legacy `A5_L3_d64_T64_s0_c1` | 7 | **Anchor.** After layer 2, position 3 holds [0,3], and positions 4–6 all read it (IIA ≥ 0.999; 0.986 of outputs changed). After layer 2, position 6 holds the window [4,6] | [0,3] + [4,6] = **7** | L (probes and IIA). Hillis–Steele predicts position 3 is read only by position 7 |
| Legacy `A5_L4_d64_T64_s0_c1` | 8 | **Anchor, chained.** [0,2] at position 2 after layer 2 is read by positions 2–7. [0,4] at position 4 after layer 3 is read by 5–7. After layer 3, position 7 holds the window [5,7] | [0,4] + [5,7] = **8** | L (probes and IIA) |
| `A5_L2_T8_s0` (fixed length) | 6 | **Anchor.** At t = 5, [0,2] at position 2 and the window [3,5] at 5. Inside the frontier, layer 2 reads overlapping, redundant sources | [0,2] + [3,5] = **6** | R. At t = 5, IIA 0.97 and 0.996 (control 0.016), replicated on fresh seeds. The full program for t = 0..5 was rejected (8 of 24 tests, all at t = 3 and 4) |
| `A5_L2_T16_s0` | 4 (positions 5–6 rising) | Possibly three pairs: layer 2 reads offsets 2 and 4 | 6 if completed | D |
| `A5_L2_T8_s1`, `s2` | 3, 4 | Hillis–Steele-like inside the frontier | 4 | D |

### The pattern across these checkpoints: anchor-and-window programs (H-BLOCK)

Bartu's `theory_and_predictions.md` registered H-BLOCK in advance: "construct a prefix at one anchor and broadcast it downstream; compose unequal blocks; use different heads for different positions". Every checkpoint where the frontier mechanism has been identified fits one shape. The output at t is

    P(j) · W(j+1 .. t)

- P(j) is the prefix [0, j], built earlier at an **anchor** position j.
- W is a short **window** product, computed locally at t. Its length is at most 3 in every case seen so far.

The coverage is the anchor's prefix length plus the window length, and it equals the measured frontier in all four checkpoints where both are known:

| Checkpoint | Anchor prefix | Window | Coverage | Frontier |
|---|---|---|---|---|
| L2, Hillis–Steele | [0,1] | 2 | 4 | 4 |
| L2 T8 s0 | [0,2] | 3 | 6 | 6 |
| Legacy L3 | [0,3] | 3 | 7 | 7 |
| Legacy L4 | [0,4] | 3 | 8 | 8 |

Hillis–Steele at L = 2 is itself a special case, with anchor [0,1] and window 2.

What this suggests, without being shown yet:
- **Coverage grows roughly additively with depth, not by doubling.** The A₅ frontiers run 2, 4, 7, 8 for L = 1–4.
- **The window, not the depth, may be the binding resource.** A window seems limited to about 3 tokens per composition step at d = 64, d_mlp = 512.
- **The same mechanism explains both surprises.** Deep models fall far below 2^L, and a shallow model with a 3-token window beats it.

Caveats:
- The two deep checkpoints are legacy: confounded by the curriculum, not registered, and their weights are gone.
- The registered L = 2 evidence covers only the frontier position.
- Error values are not explained. At most 21% of wrong outputs at any position equal a suffix product, and a2's position 4 is at 19.5%, well above chance (1/60).

## 5. Thesis, restated on the combined evidence

> When small transformers trained on the A₅ word problem fail past a finite frontier, the frontier is set by the **coverage of the anchor-and-window program they learn**: an anchor prefix plus a local window. That coverage grows roughly additively with depth, so trained models sit far below what expressivity allows (2^L, or log-depth constructions) at L ≥ 3, and can exceed 2^L at L = 2 when the window grows. The program can be extracted and causally verified at the frontier, where coverage binds. Its coverage predicts the frontier across checkpoints, and it can be compiled into a model that is exact up to its coverage.

Mapped onto the plan's claims:

| Claim | Current support |
|---|---|
| C0, revised: the frontier is set by the architecture at convergence | Untested. The legacy and validation runs are confounded or unconverged. Note: the anchor reading suggests the frontier reflects the *learned* program, which may depend on optimization. That points toward D1's third outcome, with C2 rather than C0 carrying Q1. |
| C1: a frozen program passes the causal standard | One checkpoint, frontier position only. |
| C2: coverage predicts the frontier | Matches in 4 of 4 checkpoints, but 2 are legacy and 2 are single seeds. |
| C3: a failure predicted in advance (G11) | None yet. |
| C4: signature methods miss differences between programs | Suggestive. Hillis–Steele, two-triples, anchor chains, and possibly three-pairs appear in the same architecture family. |
| C5: exact model with a certificate | Not started. Anchor programs are simple to compile: one prefix broadcast plus one window lookup per stage. |

## 6. Positioning, updated

- **Li, Guo & Andreas 2025.**
  - Their AA mechanism is an associative tree (Hillis–Steele-like), and their models are deep enough for their inputs.
  - Anchor-and-window programs are a different family: block-sequential at the anchor level, associative only inside a short window.
  - So "AA versus PAA" does not cover what shallow A₅ models learn. Whether their signatures would label an anchor program "AA" is exactly C4's test.
- **Chughtai, Chan & Nanda 2023.** Their irreducible-representation composition is a candidate for how a window product is computed (one composition step over 2–3 elements). That is plan step 2.3, untested. Their weak universality has a sequence-level analogue here: different seeds and lengths learn different programs.
- **Expressivity theory** (Barrington; Merrill & Sabharwal; Liu et al., "Shortcuts to Automata").
  - Theory gives upper bounds and log-depth constructions.
  - Our data say trained models realize additive coverage instead, and the gap is explained by the learned program. That answers Q1 ("does the failure match expressivity theory?") with a mechanism rather than a bound.
- **Tracr and decompilation work.**
  - Bartu's calibration (G3/G4) is our methodological anchor.
  - Unlike decompilation of working models, our programs must explain *failure*: where the frontier lies and what happens past it.

## 7. What can be done now (CPU), in order of value

1. **Test H-BLOCK on the converged validation L = 3 checkpoints.** `A5_L3_T8_s0` and `s2` (c_in 8, every position correct) and `A5_L3_T16_s0..s2` (c_in 5–6). These re-test the legacy L3 anchor finding on registered, saved checkpoints. Register the expected anchors and windows from probes on a discovery split, then score frontier-position IIA as in `q2q3-kary-iia-001`.
2. **Frontier-position Hillis–Steele test on the a2 checkpoint (t = 3).** This turns G9's negative result into a positive test, as G9's "next gate" asks. Register it in Bartu's format, using the untouched reserved split.
3. **An anchor-program grammar and coverage formula in `reference.py`.** Multi-layer anchors and windows, the coverage they imply, and the set of programs possible at a given depth and window size. This gives Phase 1 a quantitative prediction: c(L) ≤ c(L−1) + w.
4. **Error values.** Use the a2 checkpoint's 38 length-3 errors, and the frontier+1 positions of every checkpoint, to test what anchor programs predict past the frontier. The 19.5% at a2's position 4 is unexplained.
5. **Register for Phase 1:** additive growth of coverage with depth, window size as a function of d_mlp and heads, and the full spread across seeds.

## 8. Phase 2a results (2026-12-21, CPU, no new training)

Every test below was registered in `docs/a2/experiment_log.jsonl` before it ran, except where marked *descriptive*. Scripts are in `scripts/`; results are in `artifacts/analysis/`.

### 8.1 Infrastructure

- Bartu's G9 module now lives in `src/gwp/analysis/a2_residual.py`, with its test.
- `scripts/reproduce_g9.py` reruns G9 on `q2-q3`:
  - every number in his 876 KB result file is identical;
  - the re-fitted projectors agree to 4·10⁻¹⁵;
  - only the recorded git revision differs.
- New tools:
  - `analysis/subspace.py`: aligned-subspace patching with a2's ridge row-space method, product-preserving sources, A₅ isotypic projectors from the character table, and irrep alignments;
  - `scripts/g10_frontier.py`: G10 at a frontier position;
  - `scripts/discover.py`: probes and read maps;
  - `scripts/g11_*.py`, `scripts/signatures.py`;
  - `reference.prefix_coverage`.
- Tests: 64 pass, 2 skipped (CUDA).

### 8.2 Program families found (*descriptive*: discovery probes and read maps)

| Family | Checkpoints | Signature in the read map |
|---|---|---|
| Hillis–Steele | K1; L2 T16 s1; L3 T8 s2 (pure, coverage 8 = 2³) | The layer-l output at p is read at p + 2^l·k |
| Anchor-and-window | K2 (L2 T8 s0); L3 T8 s0; L3 T16 s0, s1 | A prefix [0, j] at an anchor j is read by every later position up to the frontier. L3 T16 s0 and s1 repeat Bartu's legacy L3 program exactly: [0,3] at 3 plus window [4,6] |
| Three pairs (partly learned) | L2 T16 s0 | Position 5 reads positions 1 and 3 |
| Redundant / diffuse | L2 T8 s2, L2 T16 s2, L3 T16 s2, L3 T8 s1 | Positions read overlapping sources |

### 8.3 Coverage predicts the frontier (Q2-2; *descriptive*)

- Coverage was computed from each checkpoint's measured holdings: binary routes over the second-to-last layer's suffix-interval probes, at probe ≥ 0.9.
- It matches the frontier **exactly in 7 of 13** checkpoints and **within one position in all 13**.
- Every overshoot is a position the model computes at 0.94–0.989, just under the 0.99 that defines c_in.

### 8.4 G10 at the frontier position

| Spec | Ridge subspace (a2 method) | 3-irrep subspace | Fit-chosen irreps |
|---|---|---|---|
| K2 anchor, t = 5 | **strong** (rank 32; IIA 0.99, random 0.29, specificity 0.99, double 0.99) | **strong** (IIA 0.99 / 0.94; random ≤ 0.009; double 0.91) | **strong** (irrep 3; IIA 0.98 / 0.96; random 0.008; double 0.93) |
| K1 Hillis–Steele, t = 3 | behavioral (ranks 48/59; IIA 0.93/0.96; gap fails) | behavioral, **localized** (IIA 0.89 / 0.88; random 0.006; double 0.74) | behavioral, localized (irrep 3; 0.89 / 0.85; double 0.71) |
| L3 T8 s0 anchor, t = 7 | behavioral (rank 59; IIA 1.00; gap fails) | behavioral (anchor 0.88, window 0.47) | behavioral (irrep 3; anchor 0.78, window 0.47) |
| L3 T8 s2 Hillis–Steele, t = 7 | behavioral (rank 59; IIA 1.00; gap fails) | ≈ 0 (the model uses 3′) | behavioral (irrep 3′; 0.14 / 0.16) |
| L2 T16 s1 Hillis–Steele, t = 3 | behavioral (rank 48; IIA 0.97/0.92) | ≈ 0 (the model uses 5) | behavioral (irrep 5; 0.68 / 0.33) |
| Other six specs | routes not confirmed (whole-vector IIA ≤ 0.54) or agreement < 0.995 | see log | L3 T16 s1 (irrep 5): anchors 0.88–0.93, windows 0.53–0.59; agreement < 0.995 |

Registered predictions for the irrep batches (`q2q3-g10-irrep3-batch-001`, `q2q3-g10-irrepauto-batch-001`): strong for 5 specs; **1 of 5 held (K2) both times**. So K2's anchor route meets G10 under three alignments, two of them fixed by representation theory rather than fitted to the interventions.

The other routes share a pattern: anchor and prefix variables localize in their checkpoint's irrep, but window variables do not (0.33–0.59), so double patches fail. The 16-dimensional standard-representation alignment (`q2q3-g10-rep-batch-001`) carries no signal (R² ≈ 0 for multi-token products): the models do not use the 4-dimensional irrep for these products.

### 8.5 Which irreducible representation carries the product (*descriptive*)

- Projecting the product's one-hot code onto A₅'s isotypic components shows each checkpoint uses one or two irreps; the others have R² ≈ 0.
- The choice follows the **initialization seed**, not depth, training length or program family:
  - seed 0, including K1: "3";
  - seed 2: "3′";
  - seed 1: "5" or "4".
- This is the weak universality of Chughtai, Chan & Nanda (2023), seen in multi-step composition.

### 8.6 G11: prospective predictions

- **Dropped-factor counterexamples fail as a test** (`q2q3-g11-*-onehot-*`).
  - Inputs that are all identity except one factor are answered correctly past the frontier by both K1 and K2, including factors the program must drop.
  - So Bartu's registered truncated-scan example does not produce failures.
  - Past the frontier the models still have token-level information. Failure grows with the number of non-identity factors: K2 at t = 6 scores 1.00 / 0.95 / 0.87 / 0.75 / 0.59 / 0.40 / 0.19 for m = 1..7.
- **Route selection passes** (`q2q3-g11-k2-route-selection-001`).
  - K2 at t = 6 chooses between its program's two routes by content: it drops x₀ when x₀ = e (accuracy 0.978) and x₃ when x₃ = e (0.974).
  - Controls are about 0.21.
  - Layer-2 attention moves to position 3 or to position 2 accordingly.
  - The hypothesis came from an exploratory table and was confirmed on new input distributions.
- The baseline of about 0.21 on generic inputs past the frontier is **partly explained** (*descriptive*):
  - K2's two routes account for 0.105 and 0.087 of outputs;
  - single adjacent swaps for about 0.05 each;
  - accuracy is 0.51 when x₀ and x₃ commute, against 0.18 otherwise.
- K1's 38 length-3 errors match no dropped or reordered factor (at most 7 of 38), but they concentrate where x₁ = e (8 of 38 against about 0.6 expected).

### 8.7 Signatures (Q2-4; *descriptive*)

- Li et al.-style state-probe staircases and activation-patching maps label 10 of 12 checkpoints "AA". That includes L3 T8 s0 (anchor) and L3 T8 s2 (pure Hillis–Steele).
- Those two have **identical** signatures (staircase [0,1,2,2,3,3,3,3]; patch maps restore only at layer-1 position 1 and layer-2 position 3), while their causal read maps differ completely.
- This supports C4.

### 8.8 Where Q2 stands against its exit criteria

| ID | Status |
|---|---|
| Q2-1 | Anchor family: K2 passes G10 under three alignments; a second checkpoint is still needed (Phase 1, or a better window alignment for L3 T8 s0). Hillis–Steele family: no checkpoint passes G10. K1's variables are localized in the irrep-3 subspace (gap ≈ 0.85), but IIA misses 0.90 narrowly |
| Q2-2 | Coverage matches the frontier within one position on 13 of 13 checkpoints (descriptive); register for Phase 1 |
| Q2-3 | **Met for K2** (route selection). The dropped-factor G11 failed and is reported |
| Q2-4 | Signatures label Hillis–Steele and anchor programs identically: C4 supported (descriptive) |
| Q2-5 | Minimal version: 4 families over 13 A₅ checkpoints, with irreps following the initialization seed |

### 8.9 Not done yet

- **Tracr transfer check for the new pipeline.**
  - Today's patching code, the subspace alignments and the G10/G11 scripts are unit-tested, and dry runs on an untrained model correctly reject everything.
  - They have not been calibrated on a compiled model, which Bartu's G4 rule asks for whenever the pipeline changes.
  - Treat every G10 pass above as provisional until that check runs.
- **Component-level circuit.**
  - All interventions are on position-level vectors and subspaces.
  - No heads or neurons were ablated or patched, and no automated circuit discovery was run (ACDC stays gated behind G5).
- **K1's reserved split** (Bartu's) was not used.
- **Exhaustive length-4 evaluation** needs approval under a2's compute policy.
