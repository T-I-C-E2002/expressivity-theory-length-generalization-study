# A2 Experiment Plan

## Status

This is a preregistered staged plan, not a report of completed experiments.

Execution has begun without rewriting the registered predictions. Stages G3, G4, and G7 passed under the pinned environment. This includes the compiler-derived scoring manifest, registered seed-zero controls, portable complete checkpoints, and exact fresh-process resume equivalence. Results are in [`findings.md`](findings.md).

The governing rule is:

> The interpretation pipeline must recover a known compiled computation before it is trusted on an unknown learned checkpoint.

No large training job, broad sweep, or dependency installation is authorized by this document. Each stage has an explicit gate. A failed gate is a result, not permission to weaken the criterion after inspection.

## Research question

Can we recover a compact executable program whose internal variables and interventions correspond to a trained transformer's computation, then use that program to predict a previously untested model failure?

The study separates four claims:

1. **Task correctness:** the model or program agrees with the mathematical target.
2. **Behavioral fidelity:** the program agrees with the checkpoint, including errors.
3. **Causal fidelity:** matched program and neural interventions agree.
4. **Predictive validity:** the frozen program predicts a new failure before model evaluation.

Success at an earlier level does not imply success at a later level.

## Current constraints

This table is the preregistration-time snapshot. Current environment and gate status are reported in [`findings.md`](findings.md).

| Item | Current state | Consequence |
|---|---|---|
| Machine | Apple M5 Max, approximately 36 GiB RAM | CPU and Apple-silicon environments are available in principle |
| Python | `python3` 3.14.7; no `python` alias | Historical stacks may require a separate interpreter |
| Scientific packages | NumPy, PyTorch, Matplotlib, JAX, Haiku absent | No experiment can run yet |
| Tracr | Absent | Calibration environment required |
| Checkpoints | No `.pt` files | Group model must be recovered externally or retrained |
| Project handout | `projects.pdf` absent | `[MLL+24]` and exact wording remain unresolved |
| Run paths | `/home/claude/runs` hard-coded | Portability repair required before new runs |
| Existing results | JSON/log evidence without model state | Prior evidence only, not reproduced findings |

## Non-goals for the first implementation cycle

- No A5 training.
- No multi-seed sweep.
- No exhaustive A5 length-four evaluation.
- No broad architecture refactor.
- No D-RASP port.
- No claim that attention or probe results identify an algorithm.
- No replacement or deletion of archived artifacts.

## Experiment record

Every substantive experiment receives an append-only record with:

| Field | Description |
|---|---|
| `experiment_id` | Stable identifier |
| `hypothesis` | The claim being tested |
| `prediction` | Quantitative result expected before execution |
| `falsifier` | Result that rejects the claim |
| `procedure` | Exact data, intervention, and metric |
| `config_path` | Resolved configuration |
| `command` | Exact command |
| `git_commit` | Source revision |
| `dirty_files` | Pre-existing and experiment changes |
| `environment` | Python, packages, platform, backend |
| `seed` | Every RNG seed |
| `model_id` | Compiler/model/checkpoint hash |
| `outcome` | Integer counts and derived metrics |
| `decision` | Accept, reject, revise, or blocked |

Predictions are never overwritten. A revision creates a new identifier linked to the old one.

## Artifact layout

Planned layout after implementation begins:

```text
research/a2/
  repository_audit.md
  theory_and_predictions.md
  tooling_analysis.md
  experiment_plan.md
  findings.md
  experiment_log.jsonl
  configs/
    tracr_mirror_equal.json
    a5_l2_seed0.json
  runs/
    <experiment_id>/
      manifest.json
      config.resolved.json
      environment.json
      command.txt
      stdout.log
      stderr.log
      metrics.json
      checksums.json
      counterexamples.jsonl
```

Large model and activation artifacts should live in a configured artifact directory and be referenced by path and SHA-256 rather than duplicated casually.

## Stage overview

| Stage | Work | Gate |
|---|---|---|
| 0 | Freeze documentation, hypotheses, and status vocabulary | G0 |
| 1 | Add mathematical reference code and unit tests | G1 |
| 2 | Create isolated environments and smoke tests | G2 |
| 3 | Compile and exhaustively validate a tiny Tracr program | G3 |
| 4 | Recover known variables with causal interventions | G4 |
| 5 | Optionally calibrate receiver-specific edge discovery | G5 |
| 6 | Freeze calibrated analysis code | G6 |
| 7 | Repair reproducibility and benchmark tiny A5 training | G7 |
| 8 | Obtain approval and train one A5 L2 checkpoint | G8 |
| 9 | Discover and freeze a candidate program | G9 |
| 10 | Test held-out fidelity and causal correspondence | G10 |
| 11 | Register and evaluate a prospective failure | G11 |
| 12 | Optionally study repair and verification | G12 |

## Stage 0: documentation freeze

Required documents:

- [`repository_audit.md`](repository_audit.md)
- [`theory_and_predictions.md`](theory_and_predictions.md)
- [`tooling_analysis.md`](tooling_analysis.md)
- this experiment plan

### Gate G0

Pass when:

- archived observations are separated from reproduced findings;
- mathematical, neural, and extracted programs use distinct notation;
- competing hypotheses and falsifiers are recorded;
- the calibration task and acceptance metrics are fixed;
- no existing artifact has been altered.

## Stage 1: mathematical reference implementation

Add a small dependency-light module for:

- finite-group multiplication;
- trusted sequential prefix products;
- ordered Hillis-Steele scan;
- configurable stride schedules;
- represented interval/offset tracking;
- structural dependency sets;
- truncated-scan counterexample construction.

Required tests:

- closure, identity, inverses, and associativity;
- repository multiplication order;
- scan equality with the sequential oracle inside coverage;
- scan disagreement on constructed beyond-coverage examples;
- noncommutative operand-order counterexamples;
- exhaustive small Z2/S3 cases;
- randomized A5 cases.

### Gate G1

Pass only if every mathematical test succeeds and the test suite can run without a model checkpoint.

## Stage 2: isolated environments

Use separate environments when compatibility requires it:

1. a modern PyTorch environment for repository models;
2. a pinned Tracr/JAX/Haiku environment based on a verified upstream revision.

Do not install into the system Python. Record exact lockfiles and upstream commits.

Initial smoke tests:

- import every declared package;
- print versions and backend;
- run a small NumPy operation;
- run a deterministic PyTorch CPU operation;
- compile and execute an upstream Tracr example;
- repeat each smoke test in a fresh process.

### Gate G2

Pass when both environments are reproducible from their lockfiles and fresh-process smoke tests succeed. If Tracr does not support the machine/interpreter combination, record the blocker before considering containers or source patches.

## Stage 3: Tracr calibration task

### Program

Use a binary mirror-equality program:

\[
r_i=x_{n-1-i},
\]

\[
y_i=\mathbf{1}[x_i=r_i].
\]

The intended RASP graph combines a supported reverse operation with a positionwise equality operation. It is selected because it has converging token and reversed-token paths, an attention-based routing step, and a final categorical operation.

Before relying on exact API names, verify the program against the pinned Tracr revision. If this composed program is unsupported, stop and register a replacement calibration using an upstream-supported multi-stage example. Do not silently simplify after seeing recovery results.

Proposed compile domain:

- vocabulary `{0,1}`;
- lengths one through four excluding BOS;
- compiler BOS and PAD symbols distinct from data tokens;
- maximum context explicitly checked for whether BOS counts;
- `causal=false` explicitly, because mirror equality requires future-token access at positions before the midpoint;
- deterministic compiler seed where exposed.

This first calibration does not match the causal mask of the group-prefix model. It tests tracing, compiler-variable alignment, subspace intervention, controls, and scoring against a known multi-stage graph. Passing it is necessary but not sufficient for transfer to the causal target.

Before A5 analysis, run a second small transfer check using an upstream-supported causal prefix task, preferably binary prefix count or prefix proportion, with `causal=true`. Freeze its exact program after the pinned Tracr API is inspected. The causal check must pass clean exhaustive agreement, no-op controls, same-value specificity, and changed-case IIA under the same metric implementation. It need not repeat optional edge discovery unless the physical graph adapter changes.

### Exhaustive domain

\[
D=\bigcup_{n=1}^4\{0,1\}^n.
\]

There are

\[
2+4+8+16=30
\]

sequences and

\[
1(2)+2(4)+3(8)+4(16)=98
\]

non-BOS output cells.

Enumeration order is increasing length, lexicographic input order, then increasing output position.

### Clean validation

For every input:

1. evaluate a plain Python oracle;
2. evaluate the RASP interpreter;
3. evaluate the compiled model;
4. compare every non-BOS output;
5. verify BOS/PAD handling separately;
6. repeat compiled evaluation in a fresh process;
7. checksum serialized parameters and outputs.

### Gate G3

Pass only if:

- Python and RASP agree on 98 of 98 cells;
- RASP and Tracr agree on 98 of 98 cells;
- all 30 sequences are exact matches;
- fresh-process outputs are identical;
- maximum-length inputs are not truncated;
- no NaN or infinity occurs.

Any mismatch blocks mechanistic calibration.

## Stage 4: semantic variable recovery

### Ground truth

Store two graphs:

- **Semantic graph:** named RASP expressions and dependencies.
- **Physical graph:** embeddings, attention heads, MLPs, residual subspaces, and unembedding.

Store a compiler-derived mapping between semantic variables/basis directions and physical components. Mark compiler-elided, constant, redundant, or no-op nodes explicitly rather than counting them as recovery failures.

### Corruptions

For every sequence and token position, flip the binary token. This gives 98 deterministic corruption cases.

For a non-center position, a flip should affect the corresponding mirror comparison pair. For an odd-length center, equality with itself remains true; these are unchanged-output controls and are excluded from changed-case denominators.

Each corruption record contains:

```json
{
  "case_id": "corr-L4-x0101-i2",
  "base": [0, 1, 0, 1],
  "corrupt": [0, 1, 1, 1],
  "corrupt_position": 2,
  "changed_output_positions": [1, 2],
  "unchanged_output_positions": [0, 3]
}
```

### Semantic intervention oracle

For semantic variable `z`, position `p`, base `b`, and source `s`, execute

\[
P^{z_p\leftarrow z_p(s)}(b)
\]

by replacing only `z_p(b)` and recomputing descendants.

Test the oracle independently:

- input-token intervention matches direct execution on the changed input;
- output intervention changes only the declared output;
- same-value intervention preserves program behavior;
- repeated execution is deterministic.

### Neural intervention

Use compiler residual labels to replace only the subspace assigned to semantic variable `z` at position `p`. Preserve unrelated dimensions from the base run.

Patching the whole residual stream is a useful broad control but does not count as semantic localization.

### Metrics

Primary changed-case IIA:

\[
\mathrm{IIA}_{\mathrm{changed}}
=\frac{1}{|C|}\sum_{(b,s,z,p,u)\in C}
\mathbf{1}\left[
M^{z_p\leftarrow z_p(s)}(b)_u
=P^{z_p\leftarrow z_p(s)}(b)_u
\right],
\]

where

\[
C=\{(b,s,z,p,u):P^{z_p\leftarrow z_p(s)}(b)_u\ne P(b)_u\}.
\]

Also report:

- all-case IIA;
- unchanged-case specificity;
- changed-case count and coverage;
- sequence-level exact IIA;
- per-variable and per-position IIA;
- component ranking AUROC/AUPRC;
- earliest deterministic counterexample.

### Deterministic scoring set

Before neural interventions, generate and freeze `scoring_manifest.json` from the compiler graph and exhaustive semantic executions. A semantic variable is eligible if all of the following hold:

- it has a compiler-provided mapping to a nonconstant residual subspace or component output;
- it is not solely BOS, PAD, input embedding, final output, or a compiler-elided alias;
- its value varies somewhere over the exhaustive domain;
- at least one valid base/source/position intervention changes a descendant non-BOS program output.

Score every eligible variable. Do not manually select a subset after observing neural results. Use every valid non-BOS position at which the variable is defined and every ordered same-length base/source pair. The manifest records the exact variables, physical sites, positions, case counts, and exclusion reason for every unscored semantic node.

Macro changed-case IIA is the unweighted mean of per-variable changed-case IIA. Each per-variable score is the micro average over all of its registered base/source/position/output cases. The primary component ranking pools all registered corruption/output cases; per-variable rankings are secondary.

Random-subspace and shuffled-alignment controls use seed zero and 100 matched draws per eligible variable, or every distinct matched control when fewer than 100 exist. These counts and seeds are fixed before model intervention outputs are inspected.

### Negative controls

| Control | Expected observation |
|---|---|
| No intervention | Identical output |
| Base activation patched into base | Identical output |
| Same semantic value from different source | No semantic output change |
| Wrong position | Low changed-output recovery |
| Unrelated residual subspace | Low recovery |
| Random matched-dimensional subspace | Low recovery |
| Shuffled semantic mapping | Poor IIA and ranking |
| Whole residual patch | May recover output but fails localization |

### Gate G4

Mandatory pass criteria:

- every scored variable has a nonempty changed-case set;
- macro changed-case IIA is at least `0.99`;
- each scored variable has changed-case IIA at least `0.95`;
- unchanged-case specificity is at least `0.99`;
- no-op controls change zero output cells;
- true alignment exceeds shuffled and random controls by at least 30 percentage points;
- the run reproduces from serialized parameters in a fresh process.

These thresholds test the methodology. They do not imply that an unknown learned model must attain the same IIA.

Before G6 and any A5 analysis, the additional causal Tracr transfer check described in Stage 3 must also pass its registered clean-agreement and node-IIA criteria. A non-causal mirror-equality pass alone is not treated as validation for causal group-prefix models.

## Stage 5: optional edge calibration

Only call an intervention edge-specific if it changes a sender-to-receiver route while preserving the sender's other outgoing routes.

If Tracr/Haiku hooks cannot isolate such routes, instrument the compiler/Craft graph or stop. Attention visualization and global sender patching are not substitutes.

Metrics:

- edge recovery AUPRC and AUROC;
- precision/recall at the number of ground-truth positive edges;
- fidelity-sparsity curve;
- stability across corruption families;
- matched random-edge controls.

### Gate G5

Required only before making edge-level or ACDC claims:

- receiver-specific intervention identity tests pass;
- edge AUPRC and AUROC are each at least `0.95` on the tiny known graph;
- precision at the true positive count is at least `0.90`;
- true edges materially outperform matched random and shuffled controls.

Failure does not invalidate node-level IIA. It blocks edge-level claims and ACDC use.

## Stage 6: pipeline freeze

After G4, freeze:

- corruption enumeration;
- intervention semantics;
- metric code;
- artifact schemas;
- competence filters;
- negative controls;
- code/config hashes.

Any material change during A5 work requires rerunning the relevant calibration gate.

### Gate G6

Pass when a clean fresh checkout plus lockfiles can reproduce all calibration metrics and checksums allowed to be deterministic.

## Stage 7: repository reproducibility repair

Make the smallest changes needed for new trustworthy group runs:

- add `--run-dir` with a repository-relative default;
- validate positional-mode choices;
- save model, optimizer, scheduler, curriculum, and RNG state;
- separate training and evaluation RNG streams;
- use `sys.executable` and checked subprocesses;
- record full resolved configuration and Git state;
- prevent silent artifact overwrite;
- add checkpoint round-trip and resume-equivalence tests.

Run 25-step and 100-step A5 L2 benchmarks only. Measure wall time, memory, checkpoint size, and deterministic behavior. These are infrastructure tests, not scientific training results.

### Gate G7

Pass when:

- portable paths work from the repository root;
- a checkpoint reloads in a fresh process;
- a tiny interrupted/resumed CPU run matches an uninterrupted run under deterministic settings;
- benchmark resource use is recorded;
- a full training estimate is available for approval.

## Stage 8: one reproducible A5 L2 checkpoint

A5 L2 is the recommended first learned target because it is noncommutative, small enough for focused analysis, and has prior archived Q2 evidence without an available checkpoint.

Proposed configuration to reproduce before changing hyperparameters:

| Parameter | Value |
|---|---:|
| Group | A5 |
| Layers | 2 |
| Width | 64 |
| Heads | 4 |
| MLP width | 512 |
| Position encoding | RoPE |
| Nominal train length | 64 |
| Test length | 128 |
| Seed | 0 |
| Base steps | 4,000 |
| Batch size | 64 |
| Learning rate | 0.002 |
| Weight decay | 0.01 |

The complete configuration must be read from and written to a resolved config rather than inferred from this table.

Training requires explicit approval after the benchmark. Do not train additional seeds merely because seed zero gives an inconvenient mechanism.

Eligibility for extraction:

- checkpoint reload succeeds;
- exhaustive lengths one and two are exact;
- exhaustive length-three cell and sequence metrics are recorded;
- positions zero through three each reach at least 99% on the fixed evaluation set;
- `break99>=4`;
- no reproducibility or numerical failure occurred.

Failure is a replication result. It triggers discussion, not an automatic sweep.

## Stage 9: discovery and candidate freeze

### Data partitions

| Partition | Purpose |
|---|---|
| Exhaustive lengths 1-2 | Sanity and initial discovery |
| Deterministic half of length 3 | Discovery |
| Other half of length 3 | Held-out behavioral test |
| Fixed sampled length 4 | Frontier test |
| Fixed sampled lengths 5-8 | Failure localization |

No candidate revision may use held-out results without creating a new candidate ID and new untouched test partition.

### Discovery sequence

1. Measure ordinary task accuracy and model errors.
2. Record attention offsets without assigning semantics.
3. Probe tokens, adjacent products, windows, prefixes, and selected segments by position.
4. Run calibrated ablation and patching controls.
5. Infer candidate variables and dependencies.
6. Compare Hillis-Steele, irregular block, local-window, positional, and other supported hypotheses.
7. Synthesize or write the smallest program consistent with discovery evidence.
8. Freeze program text, variable alignment, and predictions.

Candidate grammar may include:

- group identity and constants;
- token access;
- group multiplication and inversion;
- fixed-offset retrieval;
- position-specific block retrieval;
- conditional routing;
- finite-state transition tables;
- explicitly justified learned lookup operations.

Do not add an exception solely to repair a held-out counterexample.

### Gate G9

Pass when at least one executable candidate and at least one plausible negative-control program make different held-out or interventional predictions.

## Stage 10: held-out program validation

Measure:

\[
\Pr[P(x)\ne f(x)],
\qquad
\Pr[\widehat T_\theta(x)\ne f(x)],
\qquad
\Pr[P(x)\ne\widehat T_\theta(x)].
\]

Evaluate separately on:

- model-correct examples;
- model failures;
- each sequence length;
- adversarial distinguishing inputs;
- ordinary and intervened execution.

A5 corruption families:

| Family | Purpose |
|---|---|
| Single-token replacement | General causal tracing |
| Product-preserving adjacent replacement | Test abstraction from raw tokens to pair product |
| Product-changing adjacent replacement | Test predicted downstream changes |
| Same suffix, different omitted prefix | Test bounded trailing-window hypotheses |
| Noncommuting order pair | Test operand order |

Report intervention metrics unconditionally and with diagnostic filters for base correctness and pre-intervention program/model agreement. Conditioned metrics do not replace unconditional metrics.

Evidence classification:

| Classification | Requirement |
|---|---|
| Exact on declared finite domain | 100% model-program agreement and 100% changed-case IIA on that domain |
| Strong approximate abstraction | Held-out agreement at least 99.5%, macro changed-case IIA at least 90%, controls pass |
| Behavioral hypothesis | Ordinary agreement passes but changed-case IIA is below 90% |
| Rejected | Ordinary agreement is poor, causal predictions fail, or controls fail |

### Gate G10

Accept a strong approximate abstraction only if:

- held-out model-program agreement is at least `0.995`;
- macro changed-case IIA is at least `0.90`;
- product-preserving specificity is at least `0.95`;
- true interventions outperform matched negative controls by at least 30 percentage points;
- conclusions are stable across two fixed intervention batches;
- exact counterexamples are preserved.

No finite result is described as arbitrary-length correctness.

## Stage 11: prospective failure prediction

For an accepted candidate:

1. identify its bottleneck;
2. derive the exact failure condition;
3. generate counterexamples without querying the checkpoint;
4. append the prediction to the experiment log;
5. freeze inputs and expected outputs;
6. evaluate the checkpoint;
7. inspect whether failure follows the predicted causal route;
8. accept, reject, or revise the mechanism.

Example for coverage `C`:

- set the last `C` tokens to identity;
- place nonidentity `g` immediately before that suffix;
- predict true prefix `g` and truncated-window output `e`;
- test the model only after registration.

### Gate G11

The central research standard is met only if a frozen, causally supported program predicts a new checkpoint behavior or failure significantly better than competing hypotheses.

## Stage 12: optional repair and verification

Only after G11:

- correct the symbolic program;
- exhaustively verify bounded domains where feasible;
- consider replacing the identified neural subcircuit;
- compare original and repaired behavior;
- investigate C-RASP/Lustre/SMT verification if the program fits the formalism;
- clearly separate bounded exhaustive correctness, formal equivalence under assumptions, and arbitrary-length proofs.

No unbounded correctness claim follows from finite testing.

## Compute and approval policy

Small permitted work:

- source inspection;
- documentation;
- unit tests;
- exhaustive 30-sequence Tracr calibration;
- short 25/100-step CPU benchmarks;
- bounded activation tests after checkpoints exist.

Explicit approval required:

- installing the complete external dependency stacks if they materially alter the machine;
- any training run over 1,000 optimizer steps;
- any multi-seed run;
- any run expected to exceed 30 minutes;
- any exhaustive A5 evaluation at length four;
- any broad configuration sweep;
- D-RASP or ACDC architecture adaptation.

Stream exhaustive cases in bounded batches. Do not materialize arrays proportional to `60^4`.

## Stopping rules

Stop a run immediately on:

- nonfinite loss, logits, gradients, parameters, or metrics;
- failed group-law or target assertion;
- checkpoint reload failure;
- deterministic identity-test failure;
- unexpected tensor shape or BOS/PAD behavior;
- resource use materially exceeding the registered estimate;
- negative controls behaving like the proposed true alignment;
- an empty changed-case denominator.

Do not repair and continue under the same experiment ID. Preserve the failure and create a new registered run.

## Immediate implementation order

1. Review and freeze the four research documents.
2. Implement mathematical reference functions and tests.
3. Propose pinned environment files for approval.
4. Build the Tracr smoke test.
5. Compile and exhaustively validate mirror equality.
6. Implement the semantic intervention oracle.
7. Implement residual-subspace interventions and controls.
8. Adjudicate G4.
9. Only then prepare portable group training changes.

## Single most informative next experiment

Compile the tiny mirror-equality RASP program and determine whether residual-subspace interventions recover its known variables with high changed-case IIA over the complete 30-sequence domain.

It is cheap, exhaustive, falsifiable, and has compiler-derived ground truth. A failure prevents an unvalidated method from producing a confident but false explanation of A5.
