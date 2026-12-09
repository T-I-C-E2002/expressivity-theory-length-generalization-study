# Mechanistic Interpretability and Program Tooling

Literature checked: 2026-12-08

## Purpose

This document selects a minimal pipeline for moving from a trained checkpoint to a causally tested symbolic program.

The central distinction is:

\[
\text{synthesizing any task solver}
\ne
\text{recovering a checkpoint's actual computation}.
\]

A formally correct program can still be a false explanation of the network. Faithful extraction must reproduce the checkpoint's outputs, mistakes, and aligned counterfactual behavior.

## Local model instrumentation

The custom PyTorch model already exposes useful hooks in [`model.py`](../../expressivity-theory/model.py):

| Hook | Tensor | Interpretation |
|---|---|---|
| `resid_pre{l}` | `[B,T,d]` | Residual entering block `l` |
| `attn_pat{l}` | `[B,H,T,T]` | Attention probabilities |
| `head_out{l}` | `[B,H,T,d]` | Per-head projected residual contributions |
| `attn_out{l}` | `[B,T,d]` | Summed attention contribution |
| `mlp_post{l}` | `[B,T,d_mlp]` | Post-ReLU MLP activation |
| `mlp_out{l}` | `[B,T,d]` | MLP residual contribution |
| `resid_final` | `[B,T,d]` | Residual before final normalization |

Returning a tensor from a hook replaces the activation. Real token position `t` corresponds to activation index `t+1` because the task prepends BOS.

The current API supports node-level capture, ablation, and patching. It does not expose query/key/value tensors, pre-softmax scores, or receiver-specific residual edges. Edge-level discovery requires a tested graph adapter rather than relabeling node patches as edge patches.

## Method comparison

| Method | Inputs | Outputs | What it establishes | Limitations | Integration plan |
|---|---|---|---|---|---|
| Native hooks | Checkpoint, inputs, hook callbacks | Activations or modified logits | Instrumentation at a defined computational boundary | No semantic meaning by itself; node granularity only | Common substrate for all custom-model analyses; first add identity and shape tests |
| Linear probes | Frozen activations and semantic labels | Decodability by layer/position | A variable is linearly recoverable on the evaluated distribution | Correlational; position, leakage, and probe capacity can confound | Use to prioritize variables and sites, never as final mechanism evidence |
| Attention analysis | Attention probabilities or offsets | Routing patterns and summaries | Which positions receive attention mass | Attention does not identify the value carried or its downstream use | Use alongside value/state hypotheses and interventions |
| Ablation | Model component and replacement baseline | Change in loss, logits, or accuracy | Necessity relative to a particular baseline | Off-distribution baselines, redundancy, and broad damage | Compare zero, mean, and matched-source baselines; report effect sizes |
| Activation patching | Base/source runs and a neural site | Counterfactual model behavior | Information at the patched site can causally affect outputs | Hybrid states can be off-manifold; broad patches mix variables | Use same-value and changed-value source controls at precise positions |
| Causal abstraction / IIA | Symbolic program, neural alignment, paired interventions | Intervention agreement and counterexamples | Tested high-level variables approximately abstract neural causal behavior | Requires a proposed program/alignment; finite empirical scope | Primary endpoint for candidate-program validation |
| ACDC | Computation DAG, corruption distribution, metric, threshold | Sparse sufficient subgraph | A selected graph preserves a metric under specified patching | Sensitive to graph, metric, corruption, threshold; semantics absent | Calibrate on Tracr first; adapt only if edge-level sparsity is needed |
| RASP | Human-authored sequence program | Executable symbolic program or compiler input | Constructive transformer-style expressibility | Not a decompiler; language fragment is restricted | Candidate representation when operations fit naturally |
| Tracr | RASP program, vocabulary, max length | Compiled transformer plus known graph/variables | Ground-truth model for interpretability calibration | Bounded compilation; Haiku stack; compiled models differ from learned models | Separate pinned environment and exhaustive tiny calibration |
| Learning Transformer Programs | Data and constrained interpretable architecture | Trained discrete program-like model | Faithful extraction from that specially designed model family | Requires retraining a different architecture | Optional solver/control baseline, not an explanation of custom checkpoints |
| C-RASP synthesis/verification | Examples/specification and restricted grammar | Candidate C-RASP and proof/counterexample where supported | Solver synthesis and properties of the symbolic program | Does not connect the program to neural weights; general questions undecidable | Use after causal structure constrains candidates; verify program, then test IIA |
| D-RASP | Supported trained transformer, weights, activation data | Large faithful reparameterization, then pruned program | Closest published post-hoc transformer-to-program pipeline | Architecture and layer-normalization assumptions; simplification is empirical | Reproduce supported setup first; only then assess a custom RoPE adapter |

## Probes

Existing probe scripts include prefix, window, segment, sign, and count variables. They are useful for asking where information becomes accessible.

Required improvements:

- split train/test by sequence, not activation row;
- report chance and class balance;
- report each layer and position separately;
- control for position when labels correlate with prefix length;
- include shuffled or matched-complexity labels;
- preserve exact sample counts;
- avoid interpreting high accuracy as causal use.

For Z2 count probes, regressions must compare at least:

1. position-only prediction;
2. count-only prediction;
3. position plus count;
4. within-position count prediction.

The current pooled `R^2` can be inflated by position because expected count grows with prefix length.

## Ablation and activation patching

### Necessity

Ablating a component asks whether it is necessary relative to the replacement distribution. A mean-head ablation does not prove that the head implements one semantic operation.

Every important ablation should compare:

- zero replacement;
- global mean;
- position-conditioned mean;
- random source;
- same proposed semantic value;
- different proposed semantic value.

Robust necessity is stronger when conclusions agree across reasonable baselines.

### Transfer

Source patching asks whether a source activation transfers a predicted downstream effect. It is strongest when the candidate symbolic program specifies the exact counterfactual.

For a candidate variable `z`, the essential control is:

\[
z(b)=z(s),\qquad b\ne s.
\]

If patching source `s` into base `b` changes behavior despite an equal proposed `z`, then either:

- the neural site contains additional causally used information;
- the chosen subspace is too broad;
- the alignment is wrong;
- the patch created an off-manifold state.

This does not automatically identify which explanation is correct, but it falsifies a claim that the patched tensor is solely the variable `z`.

## Causal abstraction and IIA

Let a high-level program have variable `z` and let neural site or subspace `h` be its proposed implementation. For base `b` and source `s`, compare:

\[
P^{z\leftarrow z(s)}(b)
\]

with

\[
T_\theta^{h\leftarrow h(s)}(b).
\]

Interchange-intervention accuracy is meaningful only with explicit denominators.

Primary metric:

\[
\mathrm{IIA}_{\mathrm{changed}}
=
\Pr\left[
T_\theta^{h\leftarrow h(s)}(b)
=P^{z\leftarrow z(s)}(b)
\mid
P^{z\leftarrow z(s)}(b)\ne P(b)
\right].
\]

Always report:

- `IIA_changed`;
- `IIA_unchanged`;
- fraction and count of changed interventions;
- per-layer, patched-position, and output-position results;
- ordinary model-program agreement;
- base and source correctness filters;
- exact counterexamples.

High all-case IIA can be meaningless when most interventions predict no change.

## ACDC and edge discovery

ACDC automates pruning in a model computation graph by patching candidate edges under a chosen corruption distribution and metric. Its valid conclusion is conditional:

> The retained subgraph is sufficient for the specified metric under the specified graph, corruption, patching, and threshold choices.

It does not automatically identify a symbolic program.

Before adapting ACDC to the custom model, the project must define and test:

- graph nodes and edges;
- sender-specific contributions;
- receiver-specific edge replacement;
- clean and corrupted activation caches;
- metric normalization;
- pruning order and threshold sweep;
- held-out fidelity-sparsity curves.

The current `head_out` hook is a node contribution after output projection. Globally patching it changes every downstream receiver and is not an isolated edge intervention.

ACDC is therefore optional and gated behind Tracr calibration. Hypothesis-specific IIA can answer the immediate Q2 question without first implementing a general edge-pruning framework.

## RASP and Tracr

RASP expresses sequence operations using sequence values, selectors, aggregation, mapping, and composition. Tracr compiles a supported RASP graph into a decoder-only Haiku transformer and records residual-space variables and component allocations.

What Tracr establishes:

- the supplied supported program has a compiled transformer implementation;
- compiler annotations provide unusually strong ground truth for intermediate variables;
- interpretability methods can be evaluated against a known computational graph.

What it does not establish:

- arbitrary PyTorch models can be reverse-compiled;
- a trained group-prefix model uses the compiled mechanism;
- a method successful on a compiler-generated model will work on learned distributed representations.

Tracr should remain in a separate pinned environment. Transfer validated methods, metrics, controls, and failure modes, not weights or expected layer numbers.

## Learning Transformer Programs

Friedman, Wettig, and Chen train a constrained transformer architecture designed to discretize into a human-readable program. This is interpretability by construction.

Useful role here:

- demonstrate whether a program-discretizable architecture can learn a task;
- provide an interpretable solver baseline;
- compare the learned solver's behavior with the custom checkpoint.

Invalid use:

- treating that architecture's program as the explanation of an ordinary trained transformer.

## Program synthesis and verification

Program synthesis can search restricted grammars such as:

- finite-state transitions;
- group multiplication and inversion;
- fixed-offset retrieval;
- interval products;
- stride schedules;
- conditional routing;
- C-RASP fragments.

Synthesis from examples establishes consistency with those examples. Formal verification can establish properties of the synthesized symbolic program where the backend supports them. Neither establishes neural correspondence.

The correct sequence is:

1. use neural causal evidence to constrain variables, dependencies, and operations;
2. synthesize the smallest candidate consistent with discovery data;
3. verify the symbolic candidate against the mathematical task where possible;
4. independently test model-program and intervention agreement;
5. reject a verified task solver if it does not reproduce the model.

Jiang et al. translate supported C-RASP verification problems to synchronous dataflow/Lustre and SMT-backed model checking, and also synthesize C-RASP with local search. Applicability to a 60-class per-position A5 transduction must be demonstrated rather than assumed.

The `[MLL+24]` reference from the A2 handout remains unresolved because `projects.pdf` is unavailable. It must not be guessed.

## D-RASP decompilation

Huang et al. present the closest direct circuit-to-program method in scope:

1. reparameterize a supported trained transformer as a large D-RASP program;
2. causally prune irrelevant computation;
3. recognize or replace low-level computation with interpretable primitives;
4. measure fidelity to the original model.

Important qualifications:

- the exact initial translation relies on stated architectural and Linear Layer Norm assumptions;
- the initial program can be very large;
- pruning and readable simplification are empirically validated, not automatically exact;
- the public implementation is designed around GPT-2-style infrastructure;
- direct support for this repository's pre-LN RoPE architecture has not been established.

Integration must begin with a compatibility study:

- reproduce one supported published configuration;
- map fused QKV and residual operations;
- derive how RoPE enters D-RASP Q/K computations;
- handle pre-attention and pre-MLP layer norms plus final layer norm;
- verify unpruned model/program logits on a declared finite domain;
- only then attempt pruning.

Task accuracy is not an adequate acceptance test for the unpruned translation. It must reproduce the checkpoint.

## Solver synthesis versus decompilation

| Category | Example | Valid conclusion | Invalid conclusion |
|---|---|---|---|
| Forward construction | RASP to Tracr | A known program can be implemented by this compiled model | The trained model learned it |
| Solver synthesis | C-RASP synthesis, Transformer Programs | An interpretable program solves sampled or verified task cases | It is the checkpoint's mechanism |
| Hypothesis generation | Probes, attention, ablation | Candidate variables/components deserve intervention tests | Salience or decodability identifies the algorithm |
| Causal hypothesis testing | Patching and IIA | A proposed abstraction predicts tested neural counterfactuals | Finite high IIA proves unrestricted equivalence |
| Post-hoc decompilation | D-RASP | A supported model can be reparameterized and simplified while tracking fidelity | A high-accuracy simplified task solver is faithful |

## Recommended minimal stack

Use the following sequence for the custom PyTorch checkpoint.

### 1. Behavioral scope

Record checkpoint hash, configuration, per-position accuracy, competence range, group ordering, BOS convention, seeds, and declared input domain.

### 2. Observational triage

Use native hooks for attention summaries and position-specific probes. Produce a short list of candidate variables and sites. Do not make causal claims.

### 3. Controlled intervention atlas

At candidate sites, compare ablations and source patches across multiple baselines. Measure logits, accuracy, fraction changed, and downstream-offset effects.

### 4. Explicit program tests

Implement competing high-level programs:

- ordered Hillis-Steele;
- irregular block schedule;
- local-window baseline;
- count-derived Z2 hypothesis;
- position-only or routing-negative controls.

Run changed-case IIA for each program and preserve counterexamples.

### 5. Restricted synthesis

Only after causal dependencies are localized, synthesize a compact program from a constrained grammar. Freeze it before held-out testing.

### 6. Optional circuit pruning

Add ACDC or a local edge-pruning method only if a sparse edge-level circuit is required. Revalidate any graph adapter on Tracr.

### 7. Optional D-RASP adaptation

Attempt only after the native pipeline is reliable and the architecture gap has a documented solution.

## Tracr calibration requirements

The calibration must include:

- a supported multi-stage RASP program;
- an exhaustive small input domain;
- source-program and compiled-model clean agreement;
- compiler-derived semantic and physical graphs;
- subspace-level node interventions;
- edge interventions only if genuinely receiver-specific;
- changed-case IIA;
- component/edge recovery metrics;
- same-value, wrong-position, wrong-subspace, random, and shuffled-alignment controls;
- a fresh-process reproduction from serialized artifacts.

A compiler graph is not necessarily a unique minimal circuit. Report both recovery of compiler structure and recovery of source-program semantic dependencies.

## Decision

The minimal stack is:

\[
\boxed{
\text{native hooks}
\rightarrow
\text{controlled probes}
\rightarrow
\text{ablation/patching}
\rightarrow
\text{candidate program}
\rightarrow
\text{changed-case IIA}
}
\]

Use Tracr as a separate ground-truth calibration laboratory. Defer ACDC until edge instrumentation is validated. Treat synthesis and verification as tools for candidate programs, not neural correspondence. Treat D-RASP as a later architecture-adaptation project.

## Primary references

- Weiss, G., Goldberg, Y., and Yahav, E. (2021). [Thinking Like Transformers](https://arxiv.org/abs/2106.06981).
- Geiger, A., Lu, H., Icard, T., and Potts, C. (2021). [Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997).
- Lindner, D., Kramar, J., Farquhar, S., Rahtz, M., McGrath, T., and Mikulik, V. (2023). [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062).
- Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., and Garriga-Alonso, A. (2023). [Towards Automated Circuit Discovery for Mechanistic Interpretability](https://arxiv.org/abs/2304.14997).
- Friedman, D., Wettig, A., and Chen, D. (2023). [Learning Transformer Programs](https://arxiv.org/abs/2306.01128).
- Geiger, A., et al. (2025). [Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://arxiv.org/abs/2301.04709).
- Yang, A., and Chiang, D. (2024). [Counting Like Transformers](https://arxiv.org/abs/2404.04393).
- Jiang, H., Hague, M., Rummer, P., and Lin, A. W. (2026). [Synthesis and Verification of Transformer Programs (Technical Report)](https://arxiv.org/abs/2602.16473).
- Huang, X., Bakalova, A., Bhattamishra, S., Merrill, W., and Hahn, M. (2026). [Discovering Interpretable Algorithms by Decompiling Transformers to RASP](https://arxiv.org/abs/2602.08857).
