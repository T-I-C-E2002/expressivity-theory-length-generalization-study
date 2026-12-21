# Shallow transformers on group word problems: where they fail, which programs they learn, and how to check it

*Early draft, 2026-12-21; S₃ sections revised 2026-12-22. Begüm Cicekdag and Bartu Koksal. Every number is from a checkpoint and script in this repository. Results are labelled **registered** (prediction and decision rule written before the test ran), **post hoc** (a hypothesis formed after looking at data and then tested on fresh data), or **descriptive** (measured, no prediction).*

---

## Abstract (draft)

We train small causal transformers to output every prefix product of a sequence of group elements. We use three groups:
- Z₂, an abelian group, where the task is parity;
- S₃, solvable and non-abelian;
- A₅, the smallest non-solvable group, whose word problem is NC¹-complete.

We ask three questions. Where does accuracy break as the sequence grows? Which algorithm does the model use up to that point? Can that algorithm be extracted as a short program and verified causally?

**Findings for A₅.**
- Depth bounds the breaking point, but not by the 2^L that the standard parallel-scan construction suggests.
  - Trained models stay well below 2^L at three and four layers.
  - Two-layer models often exceed it: 7 of 15 seeds go past 2^L = 4, and 3 reach 6 positions.
- Every A₅ model whose mechanism we identified computes the output at its last correct position with an *interval program*: an ordered product of a few contiguous blocks, each computed earlier at some position.
- We find four program families:
  - the Hillis–Steele scan;
  - an "anchor-and-window" program that multiplies a prefix stored at one position by a short block computed locally;
  - a program that multiplies three adjacent pairs;
  - chained anchors in deeper models.
- The coverage of the program, measured from what each layer holds, predicts the breaking point to within one position in 18 of 19 checkpoints.
- On two independently trained models, the anchor-and-window program passes a causal-abstraction test on aligned subspaces: changed-case interchange accuracy ≥ 0.94, against ≤ 0.50 for matched random subspaces.
- Past the breaking point, a frozen program predicted new behaviour that was then confirmed (post hoc hypothesis, tested on fresh inputs). The model chooses between the program's two admissible routes according to which factor is the identity: 0.978 and 0.974 accuracy, against 0.21 for controls. Its attention shifts to match.
- The models' wrong answers past the breaking point are near misses of the *true* product in the geometry of their irrep. The share of errors per class rises with the irrep's character: 0.64 and 0.87 of errors fall in the top class, against chance 0.20 and 0.34. A program that blends the two routes' representations is rejected.
- Products are carried in one or two irreducible representations of A₅, and which ones depends on the random initialization.
- Signature methods from prior work give the Hillis–Steele and anchor programs identical labels.

**Findings for S₃ and Z₂.**
- S₃ models compute the parity (sign) quotient exactly at every trained position and make errors only in the order-3 rotation part.
- In all three two-layer S₃ models, the sign and the rotation run through separate components. One uniform layer-1 head counts reflections, and ablating it puts the sign at chance. One broad layer-2 head aggregates the rotation, and ablating it puts the rotation at chance while the sign survives.
- The model with the longest frontier implements a constant-depth solvable shortcut, *parity then signed count*. Layer 1 signs each token's rotation by the parity of the reflections before it, and layer 2 adds the signed rotations mod 3.
  - Its signed contribution is localized on fresh data by a learned subspace: interchange accuracy 0.81–0.93, against ≤ 0.07 for random subspaces and 0.29–0.37 for the same search trained toward a wrong reference reflection.
  - It falls short of our strong criterion on specificity at one site and on the three-site joint patch (0.65–0.69).
- The other two models store the exact reflection count instead of its parity. They spread each token's rotation over the next five positions, and no single-position variable carries it; their rotation variable is not yet identified.
- Z₂ models count.
- Neither family extrapolates past the trained length.

**Methods.** We calibrated the intervention pipeline on Tracr-compiled models with known variables. This exposed, and we fixed, a flaw in a common subspace rank-selection rule: it picks subspaces that decode a variable without carrying it causally.

---

## 1. Questions and contributions

The project asks three questions about small transformers trained on an algorithmic task with inputs up to a fixed length:

1. **Where does the model fail, and does the failure point agree with expressivity theory?**
2. **Which algorithm does the model compute where it is accurate?** Can it be written as a short program, read from the model, and checked causally rather than only by behaviour?
3. **Can the model be made exact on all inputs up to some length, and can that be proved?** This draft covers questions 1 and 2. Question 3 has not started.

Group word problems are a good test bed. Expressivity theory makes sharp, group-dependent statements about them:
- The word problem of a non-solvable group such as A₅ is NC¹-complete (Barrington, 1989).
- Fixed-depth transformers with logarithmic precision lie in TC⁰ (Merrill & Sabharwal, 2023).
- So unless TC⁰ = NC¹, no fixed-depth transformer solves A₅ for every length.
- A depth-L transformer can still compute the scan of 2^L elements with an associative tree (Hillis–Steele). Solvable groups such as S₃ admit constant-depth "shortcuts" (Liu et al., 2023).

The models we train are deliberately too shallow for their inputs, so failure is the object of study.

What this draft contributes:
- Frontier measurements across depth, training length and seed, with the curriculum confound removed (section 4).
- A grammar of interval programs and a procedure to read a model's program from its activations (sections 3.2–3.3). This yields four A₅ program families, each written out explicitly (section 5).
- A causal-validation standard with calibrated alignments and matched controls, and the results of applying it (section 6). That includes a flaw in a common rank-selection rule, found by calibrating on compiled models.
- A test of how well program coverage predicts the frontier (section 7).
- What happens past the frontier, including one confirmed prediction about behaviour on new inputs (section 8).
- Representation, component-level, and signature-baseline results (sections 9–11).
- The S₃ and Z₂ mechanisms (section 12).

---

## 2. Task, models and training

### 2.1 Task

- An input is x₀, …, x_{T−1}, with each xᵢ drawn uniformly from a group G.
- The target at position t is the prefix product x₀ x₁ ⋯ x_t.
- Elements of S₃, A₅ and S₅ are permutations. The product convention is (g·h)(i) = h(g(i)): g is applied first.
- A beginning-of-sequence token is prepended. The model predicts one target per position, a classification over |G| classes.
- |Z₂| = 2, |S₃| = 6 and |A₅| = 60, so chance accuracy is 1/2, 1/6 and 1/60.

### 2.2 Model

A decoder-only causal transformer:
- pre-LayerNorm blocks, each with multi-head self-attention followed by a ReLU MLP;
- rotary position embeddings (RoPE);
- residual width d = 64, 4 heads, MLP width 512, unless stated;
- 1–4 layers;
- a linear unembedding after a final LayerNorm.

### 2.3 Training

| Setting | Value | Reason |
|---|---|---|
| Optimizer | AdamW, lr 2·10⁻³, weight decay 0.01, batch 64 | Same as the earlier exploratory runs, for comparability |
| Schedule | 200 warm-up steps, then cosine decay over the step budget | Same as the earlier runs. A constant rate is recommended for future runs (section 13) |
| Training length | **Fixed T** (8 or 16), no curriculum | See below |
| Budget | 100,000 steps, with plateau stopping | A CPU budget. Most runs hit it while still improving (section 4.3) |
| Data | Fresh uniform sequences every step | No fixed training set, so memorization is impossible |
| Seeds | Separate streams for training data, evaluation and the tracking set | Evaluation never sees training batches |

**Why fixed-length training.**
- An earlier set of runs used a curriculum that lengthened sequences only once mean accuracy exceeded 0.97.
- In every one of those A₅ runs, the measured frontier was at most one position below the length the curriculum reached.
- The frontier therefore could not be separated from how far training had progressed.
- Training on a fixed length T removes this: every position below T gets the same gradient signal from the first step.

**Plateau stopping.**
- Accuracy on a fixed set of 2,048 in-distribution sequences is evaluated every 1,000 steps.
- A run stops if no trained position improves by more than 0.001 within 20,000 steps.
- The rule is meant to distinguish runs that have converged from runs cut off by the budget.

### 2.4 Checkpoints

We name checkpoints by group, depth, training length and seed, for example *A₅/L2/T8/seed 0*. The checkpoint trained with the curriculum is *A₅/L2/curriculum*:
- curriculum up to length 5;
- 4,000 updates;
- seed 0;
- otherwise the same architecture, trained by the same code.

Earlier runs whose weights no longer exist are called *earlier runs*. Only their logged metrics and analyses survive, so they are cited as exploratory and cannot be re-tested.

---

## 3. Methods

### 3.1 Measuring the frontier

**The frontier c** is the number of leading positions whose accuracy on the fixed in-distribution set is at least 0.99. Equivalently, it is the first position t with accuracy below 0.99. Since positions are 0-indexed, c is the longest prefix the model multiplies correctly.

- *Why 0.99:* A₅ chance is 1/60, and accuracy past the frontier typically drops below 0.5 within one or two positions. The threshold sits well above any partial competence and below sampling noise on 2,048 sequences.
- *Why in-distribution:* we want the failure inside the training length, where the model has been trained on every position. A failure there is a limit of the model, not of extrapolation.

### 3.2 Interval programs

The hypothesis space for A₅ is the **interval program**. At each layer and position, the residual stream may hold products of contiguous intervals, written [i, j] for xᵢ ⋯ x_j.

- A **route** for the output at t is an ordered list of parts (q, [i, j]): interval [i, j], held at position q.
- The parts must tile [0, t] in order, oldest first, with no gaps or overlaps.
- Each part must end at or before its position (j ≤ q), as causality requires.
- A program's **coverage** is the number of leading positions that have at least one route.

Examples:
- **Binary Hillis–Steele scan** (2 layers). Layer 1 holds pairs [t−1, t]. The output at t is [t−3, t−2] at t−2, times [t−1, t] at t. Coverage is 4 = 2².
- **Layer 1 holding windows of three tokens.** Binary routes give coverage 6, for example [0,2] at 2 times [3,5] at 5.

*Why this grammar:* it is the smallest one that contains the standard parallel-scan construction and the irregular block programs that our co-author's theory notes listed as alternatives in advance. It also makes coverage, and therefore the frontier, a computable property of the program. Since A₅ is non-abelian, the grammar enforces order: a product of the right factors in the wrong order is wrong.

`gwp.reference` implements the executor, the route enumerator and the coverage functions, with unit tests. For example, with offsets 1, 2, 4, … the executor reproduces the Hillis–Steele scan exactly.

### 3.3 Discovering a candidate program (descriptive)

Candidate programs are proposed from four measurements, on data drawn separately from any later test:

1. **Interval probes.** For each layer output and position t, a multinomial logistic-regression probe for every suffix product [i, t]. Activations are standardized; the fit uses L-BFGS with L2 penalty 10⁻⁴, on 8,000 training and 4,000 held-out sequences. An interval counts as *held* if held-out accuracy is ≥ 0.9.
2. **Read maps.** Replace the whole layer-ℓ output vector at position p with its value from an independent sequence. Then record the fraction of model outputs at each later position u that change. A long run of changes along a row (p read by many u) marks an *anchor*.
3. **Attention by key position.** Mean attention from each query to each key, per head and layer.
4. **Token dependency.** How much a layer output at t moves when token s is resampled, normalized by resampling the whole sequence.

*Why these four:*
- Probes say what is linearly available.
- Read maps say which positions later layers actually use.
- Attention and dependency give the routing.

None of them is a causal claim about a variable. Probes can find information a model never uses, and whole-vector patches move everything at a position at once. Discovery only proposes. Acceptance requires the test in section 3.4.

### 3.4 Causal validation on aligned subspaces

A program makes a counterfactual prediction. If the variable "[0,2] held at position 2" is replaced by its value from a source sequence, the output at the frontier position t must become [0,2]_source · [3,5]_base. We test this with interchange interventions, using the following measures.

| Measure | Definition | Why |
|---|---|---|
| Agreement | Model output equals the program output on held-out base sequences | The program must first match behaviour |
| Changed-case IIA | Fraction of interventions whose output equals the program's counterfactual prediction, counted only where that prediction differs from the unpatched output | Unchanged cases would inflate the score |
| Product-preserving specificity | The source has different tokens inside the interval but the same product; the output must not change | Separates "carries the product" from "carries the tokens" |
| Matched random control | Best IIA over 20 random subspaces of the same rank | High-rank subspaces replace most of the vector; this measures what is gained over chance |
| Shuffled control | Agreement with the prediction built from an unrelated sequence | Rules out trivial matches |
| Double patch | All route variables patched from different sources at once | Tests that the parts compose as the route says |
| Two fixed batches | Every criterion must hold in both | Stability |

**Acceptance** (strong approximate abstraction) requires all of:
- agreement ≥ 0.995;
- macro changed-case IIA over the route's variables ≥ 0.90;
- double-patch IIA ≥ 0.90;
- every specificity ≥ 0.95;
- every variable's IIA exceeding its best matched random control by ≥ 0.30;
- all of the above in both batches.

If agreement holds but a causal criterion fails, the result is a **behavioural hypothesis**. If agreement fails, the program is **rejected**. These thresholds come from our co-author's preregistered plan and were not changed after seeing data.

**Interventions act on a subspace, not a whole vector.** A patch adds (source − base)·P at the site, where P projects onto the subspace aligned with the variable. Four alignments were used:

| Alignment | Construction | Status after calibration (3.5) |
|---|---|---|
| Ridge row space, rank chosen by decoding | Centered ridge classifier for the product; the rank is the lowest whose projected classifier best decodes the product on an alignment split. This is the method of our co-author's earlier residual-state experiment | **Fails** on compiled models: can choose a subspace that decodes but does not carry the variable |
| Ridge row space, rank chosen causally | Same basis; the rank is the smallest whose IIA on a separate alignment split is within 0.01 of the best rank's | Passes calibration |
| Fixed irreducible representation | Rank-9 row space of a ridge map from the activation to the "3" isotypic component of the product's one-hot code (A₅'s irreps have dimensions 1, 3, 3, 4, 5) | Behaves correctly as a negative control on compiled models |
| Irreps chosen per checkpoint | Union of the irrep subspaces whose isotypic component the activation predicts with held-out R² ≥ 0.1 on fit data | Passes calibration |

*Why irreducible representations:* group-composition networks have been found to compose through specific irreps (Chughtai, Chan & Nanda, 2023). An irrep subspace is fixed by representation theory rather than fitted to interventions, which makes it an independent alignment. The isotypic projectors are computed from A₅'s character table and tested to be idempotent, mutually orthogonal and to sum to the identity.

**Where the test is applied: the frontier position**, the last correct position t = c − 1. There, coverage binds, and the program has only the routes it has. At interior positions the model can, and does, compute the same answer from redundant, overlapping sources, which no tiling grammar describes (section 5.6). Interior positions are reported but not used for acceptance.

### 3.5 Calibration on models with known variables

An intervention pipeline can be wrong in ways real data cannot reveal. We therefore ran the same code on models whose variables are known.

**Earlier calibration (our co-author's).**
- Two programs compiled with Tracr: mirror equality and prefix one-fraction.
- Exhaustive inputs.
- Interventions on the compiler-labelled dimensions recover each variable with changed-case IIA 1.0.
- Matched random subspaces score 0.00–0.03, and shuffled alignments about 0.50.

**Calibration of this pipeline.** We compiled the two-layer Hillis–Steele program for S₃ and for A₅ with Tracr:
- pair(t) = x_{t−1} x_t;
- out(t) = pair(t−2) · pair(t).

Details:
- The A₅ compile needed `max_seq_len = 60`, a workaround for a Tracr assembly limit when the attention value size exceeds the key size; inputs stay at length 4.
- The compiled weights run in a torch module that reproduces Tracr's forward pass and exposes our hook names.
- It matches Tracr's outputs on every input checked and is exact at t = 3.

All alignments, patching code and decision rules then ran unchanged.

| Check | S₃ | A₅ |
|---|---|---|
| True route, ridge with decoding rank | Accepted. Rank 6; ≥ 99.9% of the projector inside the compiler's `pair` dimensions; IIA 1.000 | **Not accepted.** The window variable got rank 16, entirely inside `pair`, decoding the value, yet IIA 0.009 |
| True route, ridge with causal rank | Accepted (rank 6, IIA 1.000) | Accepted (rank 60, IIA 1.000; random 0.000) |
| Wrong route ([0,0] at 0 × [1,3] at 3) | Rejected (IIA ≤ 0.025) | Rejected (IIA 0.000) |
| Irreps chosen per checkpoint | — | Accepted; all four non-trivial irreps chosen, as a one-hot code requires |
| Irrep "3" only | — | Not accepted (IIA 0.000), as expected for a one-hot code |

**The decoding-based rank rule is not safe.** On the compiled A₅ model the IIA curve by rank is:

| Rank | 16 | 32 | 48 | 60 |
|---|---|---|---|---|
| IIA | 0.16 | 0.41 | 0.75 | 1.00 |

Yet a rank-16 projection already decodes the value perfectly. *Decodable* and *causally sufficient* are different properties, so the rank has to be chosen by intervention. We do that on a separate alignment split, never on the evaluation batches.

**Calibration for S₃ counting programs.** Counting programs are not interval programs: a patched contribution moves every later output, not one route. They are tested with a separate script whose high-level model is the S₃ program of section 12.
- We compiled that program with Tracr; the compiled model is exact on all 46,656 length-6 inputs. This needed one change to Tracr: its value-set inference only admits means of the form 1/n, and we replaced it during compilation so that every mean k/n is representable.
- Under ridge and class-mean alignments with causal rank, the true sites are accepted (IIA 1.000).
- The same sites under a wrong reference reflection fall to IIA 0.20–0.26. A site before the variable is written falls to 0.28–0.32, and a parity site that also feeds the contribution to 0.24–0.35.
- The decoding rank rule again fails: it picks rank 1 for a three-valued variable.

**Learned (DAS) subspaces.** Gradient search for an orthonormal subspace cannot be calibrated on the compiled counting model, because its discretising MLPs pass no gradient: soft compiles at two sharpness settings also failed. On the compiled Hillis–Steele S₃ model, which has lookup MLPs only, DAS accepts the true route (rank 4, IIA 1.000, 0.93–0.95 of the projector inside the `pair` dimensions) and rejects the wrong route (IIA ≤ 0.09). On learned S₃ models we report DAS together with DAS trained toward a wrong program of the same form; that has the same capacity, so it measures how much DAS can fit regardless of the model.

### 3.6 Prospective predictions

A program that is causally validated at the frontier should predict behaviour it was not fitted to. We register predictions about inputs the model has never been run on, and then evaluate. Section 8 reports one family of predictions that failed and one that succeeded.

### 3.7 Signature baselines

For comparison with prior work (Li, Guo & Andreas, 2025) we compute two signatures per checkpoint:

1. **A state-probe staircase:** the first layer at which the prefix [0, t] becomes linearly decodable, per position. An associative-scan mechanism ("AA") predicts layer ⌈log₂(t+1)⌉.
2. **Activation-patching maps:** after corrupting x₀, which layer and position restore the clean output.

### 3.8 Evidence standards

- Every test with a prediction was registered in an append-only log before it ran. The registration records file hashes of the script and configuration, seeds and the decision rule.
- Each script was first run only on an untrained or unrelated checkpoint, to check it works and that it rejects a model with no program.
- Every test uses fresh random seeds, disjoint from the discovery data that proposed the hypothesis.
- Failed predictions are kept and reported (appendix A). A failed claim is narrowed or dropped, never re-tested on the same data with a moved threshold.
- One process error occurred: a shell quoting error made a log write fail while the runs went ahead. The registration text and specification files had been written beforehand, and their timestamps and hashes are recorded.

---

## 4. Where models fail

### 4.1 A₅

Frontier c by setting. Each entry is one seed; all runs use fixed-length training.

| Depth | T = 8 | T = 16 | 2^L |
|---|---|---|---|
| 2 layers | 6, 3, 4, 5, 4, 4, 4, 6, 4, 5, 4, 6, 5, 5, 3 (15 seeds) | 4, 4, 4 | 4 |
| 3 layers | 8, 7, 8 (capped by T = 8) | 6, 6, 5 | 8 |

Earlier runs, with the curriculum and 4,000 + 6,000 updates:

| Depth | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| c | 2 | 3–4 (width 128: 5) | 4 → 7 | 5 → 8 |

The observations:
- **2^L is not a ceiling at L = 2.** 7 of 15 two-layer T = 8 seeds pass 4. Three reach 6, one of them stopped by the plateau rule, with position 5 at 1.00 and position 6 at 0.02.
- **Deeper models fall far short of 2^L.** At L = 3 the frontier is 5–8 against 8; at L = 4 (earlier runs) it is 8 against 16. Across L = 1–4 the frontier grows roughly additively, 2, 4, 7, 8, rather than by doubling.
- **The training length matters at fixed depth.** Two-layer models trained at T = 16 all stop at 4, while at T = 8 they range from 3 to 6. Three-layer models at T = 16 reach 5–6, against 7–8 at T = 8. With most runs budget-limited (4.3), this may be an optimization effect: at T = 16, most trained positions are past any program's coverage, and their gradients may interfere.

### 4.2 S₃ and Z₂

| Group | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| S₃ (earlier runs, curriculum) | 4 | 7–8 | 11–13 | 11–15 |
| S₃ (fixed T = 16) | — | 12, 16, 12 | — | — |
| Z₂ (earlier runs, curriculum, T = 64) | 24–38 | 52 | 38–48 | 39–54 |

- S₃ exceeds 2^L at every depth.
- Z₂ reaches tens of positions in-distribution, though a one-layer model fails after 24–38.
- **No model of any group extrapolates past its training length.** Accuracy at untrained positions is at chance (1/2, 1/6, 1/60).
- As a positive control, a two-layer model trained on *majority* to length 64 scores 0.968 at length 256. So the architecture and code can extrapolate on a task in TC⁰ that does not require composition.

### 4.3 Caveat: most runs did not converge

Under the 100,000-step budget, 13 of the first 15 fixed-length runs were still improving when they stopped, and 11 of the next 12 also hit the budget. Every frontier above is therefore a lower bound, and the dependence on T and seed may shrink with longer training. A grid trained to convergence, with a constant learning rate, more seeds and depths, and a 500,000-step cap, is registered and needs GPUs (section 13).

---

## 5. The programs A₅ models learn

Each family below is described by what its layers hold (probes), what its outputs read (read maps and attention), and how the output at the frontier position is formed. Section 6 gives the causal tests.

### 5.1 Hillis–Steele scan

Models: A₅/L2/curriculum; A₅/L2/T16 seeds 0 and 1 (at t = 3); A₅/L3/T8/seed 2 (three layers); one earlier two-layer run.

```
layer 1:   h1(t) = x_{t-1} · x_t                      (pairs)
layer 2:   h2(t) = h1(t-2) · h1(t)                    (blocks of 4)
layer 3:   h3(t) = h2(t-4) · h2(t)                    (blocks of 8; three-layer model only)
output at t: the longest block ending at t that starts at 0
coverage: 2^L
```

- In the three-layer model, the layer-1 output at p is read at p, p+2, p+4 and p+6, and the layer-2 output at p is read at p and p+4. That is the stride-doubling signature.
- The layers hold pairs, then [t−3, t], then [0, t].
- In the curriculum model, an earlier registered experiment found that position 2's output does not read position 1 (0 changes in 3,540 interventions), as Hillis–Steele predicts.

### 5.2 Anchor and window, two triples

Models: A₅/L2/T8 seeds 0 and 7 (frontier 6). Seed 13 holds triples but uses a different route at t = 4.

```
layer 1 (window of three):  at every p, hold  x_p,  x_{p-1}·x_p,  x_{p-2}·x_{p-1}·x_p
                            (three heads attend to p-1 and p-2; the MLP composes)
layer 2 (binary, by position):
    t = 0, 1, 2:  output the layer-1 interval [0, t] already held at t
    t = 3:        redundant: reads x_0 at 0 and [0,1] at 1 (overlapping), plus [2,3] at 3
    t = 4:        mostly [0,1] at 1 · [2,4] at 4; about 13% via [0,2] at 2
    t = 5:        [0,2] at 2 · [3,5] at 5               <- the frontier route
    t = 6:        no route covers [0,6]. The model chooses by content:
                  if x_0 = e:  [1,3] at 3 · [4,6] at 6
                  if x_3 = e:  [0,2] at 2 · [4,6] at 6
coverage: 3 + 3 = 6
```

The position-2 prefix [0,2] serves as an *anchor*. At the frontier, every non-start-token head in layer 2 attends to it (attention mass 0.92–0.94).

### 5.3 Three pairs

Model: A₅/L2/T8/seed 11 (frontier 6, stopped by the plateau rule). A₅/L2/T16/seed 0 is partly learned.

```
layer 1:   pairs  h1(p) = x_{p-1} · x_p
layer 2 at t = 5:   [0,1] at 1 · [2,3] at 3 · [4,5] at 5      (three parts)
coverage: 2 · 3 = 6
```

This is the same coverage as two triples, with the work split differently: layer 1 does less and layer 2 composes three blocks instead of two. In the read map, position 5 reads positions 1 and 3 (0.98 each).

### 5.4 Chained anchors in three- and four-layer models

| Model | Anchor | Window | Coverage | Frontier |
|---|---|---|---|---|
| A₅/L3/T8/seed 0 | [0,3] at 3, after layer 2; read by positions 5–7 | [4, t] at t, after layer 2 | 4 + 4 = 8 | 8 |
| A₅/L3/T16/seeds 0, 1 | [0,3] at 3 | [4,6] at 6 | 7 | 6 (position 6 at 0.989 and 0.978) |
| Earlier three-layer run | [0,3] at 3 | [4,6] at 6 | 7 | 7 |
| Earlier four-layer run | [0,2] at 2 after layer 2; [0,4] at 4 after layer 3 | [5,7] at 7 | 8 | 8 |

The three-layer T = 16 models, trained by new code from new seeds, reproduce the earlier three-layer program exactly.

The pattern across depths is a prefix at one anchor plus a window of at most 3–4 tokens. Coverage then grows by roughly one window per layer, which is additive. It does not double, as Hillis–Steele does.

### 5.5 Diffuse or redundant models

A₅/L2/T8 seed 2, A₅/L2/T16 seed 2, A₅/L3/T16 seed 2 and A₅/L3/T8 seed 1 have frontier positions that read several overlapping sources. No single route is confirmed for them (section 6).

### 5.6 Interior positions are not tilings

In A₅/L2/T8/seed 0 we tested the full position-dependent program for t = 0–5 (registered): every admissible binary route, with single and double patches.

- 16 of 24 tests pass, covering every test at positions 0, 1, 2 and 5.
- Position 4 fails narrowly (0.87–0.895).
- Position 3 fails at about 0.5. Layer 2 there reads x₀ from position 0 *and* [0,1] from position 1, two sources that overlap. Patching one makes them inconsistent, and no tiling of [0,3] explains more than 0.47 of the patched outputs.

**The clean program is exact where coverage binds and redundant where it does not.** This is why acceptance is scored at the frontier position (section 3.4).

---

## 6. Causal validation at the frontier

Changed-case IIA uses the minimum over the two batches; "random" is the best matched random subspace.

| Model, family, frontier position | Alignment | Rank | IIA per variable | Random | Double | Specificity | Result |
|---|---|---|---|---|---|---|---|
| A₅/L2/T8/seed 0, two triples, t = 5 | ridge, causal rank | 32 | 0.992, 0.995 | 0.39 | 0.990 | 0.99 | **accepted** |
| | irrep "3" | 9 | 0.988, 0.940 | 0.009 | 0.908 | 0.99 | **accepted** |
| | irreps per checkpoint (chose "3") | 9 | 0.983, 0.963 | 0.008 | 0.926 | 0.99 | **accepted** |
| A₅/L2/T8/seed 7, two triples, t = 5 | ridge, causal rank | 48 | 0.940, 0.947 | 0.50 | 0.932 | ≥ 0.96 | **accepted** |
| | irreps per checkpoint (chose "4") | 16 | 0.893, 0.865 | 0.04 | 0.792 | 0.99 | behavioural (IIA just under 0.90) |
| A₅/L2/curriculum, Hillis–Steele, t = 3 | ridge, causal rank | 48, 59 | 0.931, 0.961 | 0.72, 0.94 | 0.913 | ≥ 0.98 | behavioural (gap fails) |
| | irrep "3" | 9 | 0.890, 0.878 | 0.007 | 0.736 | ≥ 0.96 | behavioural (localized; IIA under 0.90) |
| A₅/L2/T16/seed 1, Hillis–Steele, t = 3 | ridge, causal rank | 48, 59 | 0.969, 0.931 | 0.74, 0.83 | 0.932 | ≥ 0.95 | behavioural |
| A₅/L2/T8/seed 11, three pairs, t = 5 | ridge, causal rank | 48–60 | 1.000, 0.989, 0.999 | 0.83–1.00 | 0.979 | 1.00 | behavioural (not localized) |
| A₅/L3/T8/seed 0, anchor, t = 7 | ridge, causal rank | 48, 60 | 0.998, 1.000 | ≈ 1.0 | 0.996 | 1.00 | behavioural (not localized) |
| | irrep "3" | 9 | anchor 0.875, window 0.467 | 0.006 | 0.330 | 1.00 | anchor localized, window not |
| A₅/L3/T8/seed 2, Hillis–Steele, t = 7 | ridge, causal rank | 60, 60 | 0.998, 0.997 | ≈ 1.0 | 0.994 | 1.00 | behavioural (not localized) |
| A₅/L3/T16/seed 1, anchor, t = 5 | irreps per checkpoint (chose "5") | 25 | anchor 0.876, window 0.528 | 0.13 | 0.427 | ≥ 0.95 | agreement 0.994 < 0.995 |

What the table shows:
- **The two-triples anchor program is accepted on two independently trained models** under the calibrated causal-rank alignment. On one of them it is also accepted under two alignments fixed by representation theory (rank 9). Matched random subspaces of that rank score below 0.01.
- **Most other routes are confirmed behaviourally but not localized.** Whole-vector and subspace interventions follow the program (IIA ≥ 0.93), but the variables occupy most of the residual stream (rank 48–60 of 64). There, random subspaces of the same rank do almost as well. This is a limit on *localization*, not on the program.
- **Irrep subspaces localize anchors better than windows.** In every model where both were tested, the anchor or prefix variable is carried by the model's irrep (0.78–0.93), but the window variable is not (0.33–0.59).
- A factored-window alternative, that the window is read as two separate sub-products, was registered and rejected (IIA 0.00 for both factors).

Routes not confirmed even by whole-vector patching:
- A₅/L3/T16/seed 0 at t = 5 (IIA ≤ 0.42);
- A₅/L3/T8/seed 1;
- A₅/L2/T16/seed 2 and A₅/L2/T8/seed 2, which read redundant sources at t = 3;
- A₅/L2/T8 seeds 9 and 13, partly confirmed.

---

## 7. Coverage predicts the frontier (descriptive)

For each A₅ checkpoint we built what the second-to-last layer holds from the interval probes (accuracy ≥ 0.9). We then computed the coverage of binary routes over those holdings and compared it with the measured frontier.

| Checkpoint | Frontier | Coverage | Checkpoint | Frontier | Coverage |
|---|---|---|---|---|---|
| L2/T8/s0 | 6 | 6 | L3/T8/s0 | 8 | 8 |
| L2/T8/s1 | 3 | 4 | L3/T8/s1 | 7 | 6 |
| L2/T8/s2 | 4 | 4 | L3/T8/s2 | 8 | 8 |
| L2/T8/s3 | 5 | 4 | L3/T16/s0 | 6 | 7 |
| L2/T8/s7 | 6 | 6 | L3/T16/s1 | 6 | 7 |
| L2/T8/s9 | 5 | 5 | L3/T16/s2 | 5 | 6 |
| L2/T8/s11 | 6 | **4** | L2/T16/s0 | 4 | 5 |
| L2/T8/s12 | 5 | 4 | L2/T16/s1 | 4 | 4 |
| L2/T8/s13 | 5 | 6 | L2/T16/s2 | 4 | 4 |
| L2/curriculum | 4 | 4 | | | |

- **Coverage matches the frontier exactly in 9 of 19 and is within one position in 18 of 19.** Every overshoot is at a position the model computes at 0.94–0.99, just under the frontier threshold.
- The one miss, L2/T8/seed 11, is the three-pairs model. Its route has three parts, and binary routes cannot count it.
- A version restricted to positions the read map shows are read, allowing up to five parts, does worse (7 of 19 within one). Read maps register dependence even where outputs are wrong.
- A registered prediction that coverage would be within one position on every new two-layer seed that passed 2^L failed on seed 11, for the reason above.

---

## 8. Past the frontier

### 8.1 Dropped-factor counterexamples do not produce failures (registered; failed)

A pure interval program with coverage C ignores x₀ at position C. So an input that is the identity except for x₀ = g should give the wrong answer e.

We registered this for the two-triples model at t = 6 and the curriculum Hillis–Steele model at t = 4, over all 59 non-identity g and every position of the single non-identity token. **Both models answer all such one-hot inputs correctly**, including at the factors their programs must drop. Past the frontier, the models still carry token-level information. They fail only when the composition is too large.

### 8.2 Failure grows with composition load (descriptive)

Accuracy at t = 6 of the two-triples model, by the number m of non-identity factors at random positions:

| m | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Accuracy | 1.00 | 1.00 | 0.95 | 0.87 | 0.75 | 0.59 | 0.40 | 0.19 |

With exactly two non-identity factors, accuracy is ≥ 0.97 for every pair of positions **except (0, 3), at 0.18**. Positions 0 and 3 are exactly the two factors that the program's two admissible routes at t = 6 drop.

### 8.3 Content-dependent route selection (post hoc hypothesis, registered test; confirmed)

**Hypothesis:**
- at t = 6 the model uses the route that drops x₀ when x₀ = e, and the route that drops x₃ when x₃ = e;
- it is near-exact whenever either factor is the identity;
- otherwise it falls to a baseline.

**Test:** 40,000 fresh uniform sequences per condition, never queried before.

| Inputs | Predicted | Measured |
|---|---|---|
| x₀ forced to e | ≥ 0.90 | **0.978** |
| x₃ forced to e | ≥ 0.90 | **0.974** |
| x₁ forced to e (control) | ≤ 0.40 | 0.215 |
| x₅ forced to e (control) | ≤ 0.40 | 0.209 |
| Uniform | ≤ 0.40 | 0.211 |

The mechanism shows in attention. With x₀ = e, layer-2 heads at query 6 put 0.71–0.79 of their mass on position 3, the route that drops x₀. With x₃ = e, they move 0.73–0.77 to position 2. Otherwise they split about 0.35 / 0.62.

A frozen program with a fixed route predicts only one of the two conditions. **The extracted program, together with the routing rule visible in its attention, predicts behaviour on inputs the model has never seen.**

### 8.4 The remaining baseline (descriptive)

On generic inputs at t = 6, the model is correct 0.208 of the time, far above 1/60. Its outputs break down as:
- the drop-x₀ route's answer: 0.105;
- the drop-x₃ route's answer: 0.087;
- products with two adjacent factors swapped: about 0.05 each.

Accuracy is 0.51 when x₀ and x₃ commute and 0.18 when they don't. About half of the baseline is not explained by any symbolic alternative we tested.

The curriculum model at t = 4 (accuracy 0.199) most often drops x₂ (0.132), not x₀ (0.074), consistent with its read map. Its 38 errors at length 3 (from an exhaustive evaluation) match no dropped or reordered product, but they concentrate where x₁ = e (8 of 38, against about 0.6 expected).

### 8.5 Past the frontier the model does not blend its routes (registered; rejected)

A natural representation-level account of the errors works as follows:
- layer 2 averages the irrep representations of the two admissible routes, weighted by its own attention;
- the readout then picks the nearest group element.

For a real orthogonal irrep, ⟨ρ(g), ρ(h)⟩ = χ(g⁻¹h), so this program has no fitted parameters:

  output = argmax over g of  a·χ(g⁻¹·P_A) + b·χ(g⁻¹·P_B)

Here P_A and P_B are the two route products, and a, b are the measured attention on positions 2 and 3. Registered predictions were agreement ≥ 0.50 overall, ≥ 0.40 on wrong answers, and beating every simpler alternative by 0.05. **All three fail:**

| Program at t = 6 | Agreement with the model's output | When the model is wrong |
|---|---|---|
| Blended routes | 0.162 | 0.163 |
| Hard route selection | 0.173 | 0.179 |
| Exact product | 0.208 | 0 |
| Each single route | 0.089 / 0.104 | 0.091 / 0.112 |

The model's logits barely correlate with the blend's scores (mean r = 0.08).

### 8.6 Errors are near misses of the true product in the model's irrep (post hoc hypothesis, registered test; confirmed)

**Where the model's logits point.** Correlating the logits at t = 6 with χ(g⁻¹·Q), for candidate products Q and each irrep:
- they track the **true product** in the model's own irrep: r = +0.46 for the anchor model (irrep "3") and +0.49 for the second two-triples model (irrep "4");
- they track none of the route products or partial products (|r| ≤ 0.09), and nothing in the other irreps (≈ 0).

**Hypothesis.** The model reads out a degraded version of the true product's representation. A wrong output g should then be biased toward elements with large χ(g⁻¹·truth): toward the conjugacy class of g⁻¹·truth with the largest non-identity character.

**Test.** Registered, on 60,000 fresh sequences. Share of errors per class of g⁻¹·truth, with chance in brackets:

| Model (irrep) | Class with largest χ | Next | Next | Lowest |
|---|---|---|---|---|
| Anchor, seed 0 ("3") | χ = +1.62: **0.64** (0.20) | χ = 0: 0.23 (0.34) | χ = −1: 0.08 (0.25) | χ = −0.62: 0.06 (0.20) |
| Two triples, seed 7 ("4") | χ = +1: **0.87** (0.34) | χ = 0: 0.13 (0.25) | χ = −1: 0.001 (0.20) | χ = −1: 0.001 (0.20) |

Both predictions hold (≥ 0.50 and ≥ 0.60 registered), and in both models the share of errors rises with χ.

**So past the frontier, the models don't compute a wrong product.** They compute an imprecise representation of the right product, and their errors are its nearest neighbours in the geometry of their irrep. This predicts the distribution of wrong answers from the representation alone. It does not predict each wrong value: the most likely class still has 12 or 20 members.

### 8.7 How far the extracted program reproduces the model, right and wrong

| Region | What the extracted description predicts | Evidence |
|---|---|---|
| Inside coverage | The output, and the intermediate variables causally | Acceptance at the frontier position (section 6); interior positions redundant (5.6) |
| One position past coverage, which inputs fail | Near-exact when either droppable factor is the identity, baseline otherwise | Route selection (8.3) |
| One position past coverage, which wrong answers | The class of g⁻¹·truth, ordered by the irrep's character | Error geometry (8.6) |
| One position past coverage, the exact wrong value | Not predicted. The best single program agrees on 0.17–0.21 of outputs | 8.4, 8.5 |
| The last trained position, inputs off the training distribution | Not predicted | 8.1 and the t = 7 behaviour |

A program that reproduces every wrong answer exactly would need composition steps copied from the model's own tables. That would restate the network rather than explain it. The representation-level account explains *why* errors take the values they do, which is the more useful claim.

---

## 9. Representations (descriptive)

We projected the one-hot code of the pair product [0,1], held at position 1 after layer 1, onto each isotypic component of A₅'s regular representation. We then measured how well a linear map from the activation predicts each component (held-out R²).

| Initialization seed | Models | Irreps carrying the product (R²) |
|---|---|---|
| 0 | L2/T8, L2/T16, L3/T8, L3/T16, L2/curriculum | "3" in all (0.32–0.93) |
| 1 | L2/T8, L2/T16, L3/T8, L3/T16 | "5" (0.20–0.27), "3" and "5" (0.31, 0.26), or "4" (0.34) |
| 2 | L2/T8, L2/T16, L3/T8, L3/T16 | "3′" in all (0.32–0.68); two two-layer models also show a weaker "4" component (0.10–0.19) |
| 7 | L2/T8 | "4" |

All other components have R² ≈ 0.

- **Each model carries the product in one or two irreps, and the choice follows the initialization seed**, across depth, training length, program family and training regime.
- A likely reason: with our code, models with the same seed start from identical embedding and first-layer weights, whatever their depth.
- This is the weak universality reported for single group compositions (Chughtai, Chan & Nanda, 2023), seen here in multi-step composition.
- The labels "3" and "3′" denote A₅'s two Galois-conjugate three-dimensional irreps. Which is which is a convention.

---

## 10. Components (registered in part)

In the two-triples model (A₅/L2/T8/seed 0) we patched single heads and MLP neurons from sources that change only the anchor or only the window.

**Layer-2 routing of the anchor at t = 5:**
- head 0 alone transfers 0.54 of the anchor;
- heads {0, 1, 3} together transfer 0.76. The registered prediction was ≥ 0.90, so it failed;
- head 2, which mostly attends to the start token, transfers 0.00 (registered prediction ≤ 0.10, confirmed);
- resample-ablating head 0 drops accuracy to 0.018.

**Layer-1 heads:** no single head transfers the anchor or the window, yet ablating any one drops accuracy to 0.06–0.19. Gathering the tokens is spread across heads.

**MLP neurons:**
- Transferring the window or anchor product through layer 1's MLP needs essentially all 512 neurons (0.87). The top 32 by attribution carry only 13–15% of the attribution mass.
- The final composition in layer 2's MLP needs about 256 neurons for 0.90.

The curriculum Hillis–Steele model is similar. **There is no sparse neuron-level circuit; composition is dense.** We did not run automated circuit discovery, because its edge-level claims would first need their own calibration on compiled models.

---

## 11. Signature methods do not separate the families (descriptive)

- State-probe staircases and activation-patching maps label 10 of 12 checkpoints "AA" (associative).
- That includes A₅/L3/T8/seed 2 (pure Hillis–Steele) and A₅/L3/T8/seed 0 (anchor). Those two have **identical** signatures: staircase [0, 1, 2, 2, 3, 3, 3, 3], with restoration only at layer-1 position 1 and layer-2 position 3.
- Their read maps, which are causal, differ completely.

Programs with different internal organization, and in two-layer models different coverage, can get the same signature label.

---

## 12. S₃ and Z₂

### 12.1 The sign/rotation split (descriptive)

S₃ ≅ Z₃ ⋊ Z₂: the rotations form A₃ ≅ Z₃, and the quotient is the sign. Writing each element as rᵃ s_kᵇ, with r the 3-cycle and s_k one of the three reflections (k = 0, 1, 2), the prefix product is

  x₀⋯xₜ = r^{Rₜ} s_k^{Pₜ},  Pₜ = Σ bᵢ mod 2,  Rₜ = Σ cᵢ mod 3,  cᵢ = (−1)^{P₍ᵢ₋₁₎} aᵢ.

This is the constant-depth shortcut that solvability allows (Liu et al., 2023), which we call *parity then signed count* (PSC). Layer 1 finds the parity before i and signs the token's rotation; layer 2 adds the cᵢ mod 3 and the bᵢ mod 2. Both sums are independent of order, so the length limit is counting precision, not 2^L. The rotation coordinate, and so cᵢ, depends on the reference reflection k.

In the three S₃/L2/T16 models (frontiers 12, 16, 12):
- **The sign is exact.** It is linearly decodable at every position 0–15 from the final layer (1.00). Inside the training length every error keeps it (0.995–1.000 up to t = 16), while accuracy falls to 0.81–0.85; the errors are confined to the rotation. Past the training length the sign fails too: errors keep it only 0.36–0.52 of the time at t = 17–23 (chance 0.40).
- **No interval program fits.** No contiguous product longer than one token is linearly decodable after layer 1 in any model (≤ 0.75).
- **The same components in every model.** Mean-ablating one uniform layer-1 head puts the sign at chance (0.49–0.51); the model counts reflections, as Z₂ models count ones. Ablating one broad layer-2 head leaves the sign at 0.996–1.000 and puts the rotation at chance by t = 9.
- **Accuracy decays gradually past the frontier**, with no cutoff at a coverage number, as an approximate count would.

### 12.2 One model runs parity then signed count (registered)

In the model with frontier 16 (seed 1):
- The contribution c is linearly decodable after layer 1 at every position, at 0.99–1.00 under reference k = 2 and 0.81–0.98 under k = 0, 1.
- Position t's layer-1 output depends on earlier tokens only through their sign. Replacing an earlier token by another with the same sign moves it by 0.05, against 0.32 for any other token. This is what computing cₜ needs.
- Patching only position i's layer-1 output transfers a change of token i's rotation to the output 0.99 of the time.

Registered tests, at c@5, c@7 and c@10 after layer 1, scored at t = 12 and 15 (two causal batches of 4,000):

| Alignment | IIA (k = 2) | Random max | Same alignment, wrong k | Specificity | Joint patch of 3 sites | Decision |
|---|---|---|---|---|---|---|
| Ridge (decoder side), causal rank | 0.000–0.001 | ≤ 0.03 | 0.000–0.001 | 1.00 | 0.00 | behavioral hypothesis |
| Class means (encoder side) | 0.61–0.79 | ≤ 0.011 | 0.18–0.31 | 0.85–0.92 | 0.48–0.51 | behavioral hypothesis |
| DAS, causal rank 6–8 | 0.81–0.93 | ≤ 0.07 | 0.29–0.37 (DAS trained under k = 0, 1) | 0.92–0.99 | 0.65–0.69 | behavioral hypothesis |

Readings:
- **The contribution is localized, and its coordinate is identified.** Under every alignment that carries it, the wrong references reach about a third of the true one. Under DAS, c@10 meets every per-variable criterion (IIA 0.92–0.93, specificity 0.98).
- **Decodable is not causal, again.** The ridge directions decode c (selection accuracy 1.0) and carry no effect at all. The rank-2 class-mean span holds c only partly (decodable 0.92–0.94, against 1.00 for the full vector). Its specificity failures change the rotation, not the sign (0.4–3% sign flips), and the span does not hold the previous position's contribution or the running rotation.
- **Not yet G10.** The strong criterion fails on c@5's specificity (0.92) and on the joint patch.
- **Shuffles (registered; failed as stated).** Permuting tokens among positions with equal (sign, parity before) keeps every count, and moves the output distribution less than a matched control: total variation 0.0022 vs 0.0049 at length 16, and 0.037 vs 0.060 at 17. The registered threshold of half the control holds at 16 and fails at 17. Permuting the contributions under k = 2 is the least disruptive of the three references, but only slightly (0.042 vs 0.045 at length 17). The order of tokens still matters to the model past its frontier.

### 12.3 Two models spread each token over several positions (descriptive; open)

In the models with frontier 12 (seeds 0 and 2):
- **Layer 1 stores the exact reflection count**, linearly decodable at ≥ 0.996 at every position. Its parity and every cᵏ are decodable only nonlinearly (MLP probe 0.95–0.99, linear ≤ 0.6). They are not linear after LayerNorm or in any layer-2 head's values either.
- **No layer-2 head selects keys by parity.** Attention mass grouped by the key's parity, or by its agreement with the query's parity, has ratios of 0.92–1.10.
- **Each token's rotation is spread over the following positions.** Position t's layer-1 output depends on the full identity of the last three tokens (0.75, 0.48, 0.33 at offsets 1–3, with or without matching sign). Patching position i alone transfers a change of token i's rotation 0.20–0.24 of the time; patching positions i..i+3 transfers 0.61–0.67.
- **Rejected candidates:**
  - a signed contribution at one position;
  - a count-token program (registered; patching the count subspace gives IIA ≤ 0.14);
  - signed sums over windows of 2–5 tokens (not decodable);
  - the contribution aligned jointly over four positions, by class means or by DAS (exploratory, IIA 0.09–0.27).

The rotation reaches the output only through the broad layer-2 head, whose output averages per-position value vectors. Either those values sum to the rotation through a quantity that is not cᵢ (for example a telescoped contribution, cᵢ plus local terms that cancel in the sum), or the head carries it through its attention pattern. Neither is tested yet.

**Interpretation.** Every S₃ model splits sign from rotation, as solvability allows. The cleanest model implements the textbook shortcut with a localized, causally identified contribution. The others reach a lower frontier with an exact count and a distributed rotation code. None of these runs converged (they stopped at the 100,000-step budget; section 4.3), and the training runs kept no intermediate checkpoints. So we cannot yet say whether the second mechanism is a stage on the way to the first.

### 12.2 Z₂ counts (earlier runs; descriptive)

- Shuffling the prefix preserves the model's predictions (≥ 0.92 agreement up to length 60), as counting predicts and an order-dependent scan does not.
- The number of ones is linearly decodable from the residual stream (R² 0.97–1.00).
- Attention is broad.
- Models still fail past the training length (chance at 64 and beyond), and a one-layer model fails in-distribution after 24–38 positions.

---

## 13. Discussion

**Against expressivity theory.**
- Theory gives upper bounds and constructions: 2^L positions by an associative tree at depth L, and log depth for A₅.
- Trained models realize something else:
  - at depth ≥ 3, anchor programs whose coverage grows by a window of 3–4 tokens per layer, far below 2^L;
  - at depth 2, sometimes a program that exceeds 2^L, because one layer composes windows of three (or a later layer composes three pairs).
- The gap between what the architecture can express and what training finds is explained, model by model, by the coverage of the extracted program. This answers question 1 with a mechanism rather than a bound. It also predicts the frontier: within one position on 18 of 19 checkpoints.

**Against signature-based studies.**
- Li, Guo & Andreas (2025) distinguish associative and parity-associative mechanisms using signatures, in models deep enough for their inputs.
- Our models are too shallow. Their mechanisms are interval programs with anchors, and the signatures do not separate them.
- The causal standard (aligned subspaces, product-preserving specificity, matched random controls, calibration on compiled models) is what separates them.

**On representation.**
- Products live in specific irreps chosen by the initialization.
- This links multi-step composition to single-step results on group composition (Chughtai, Chan & Nanda, 2023).
- It gives an alignment that is fixed by theory rather than fitted, and that localizes the anchor variables down to rank 9.

**Limitations.**
- Single CPU-trained checkpoints, most budget-limited. Each program family is supported by one to three models.
- Several routes are confirmed only behaviourally, because their variables are not localized; window variables in particular resist localization.
- The prediction confirmed in section 8.3 came from an exploratory table, although it was tested on fresh input distributions.
- Past the frontier we predict which inputs fail and the distribution of wrong answers, but not each wrong value (section 8.7).
- The earlier runs that show the four-layer anchor chain no longer have weights.
- Question 3 (exact models with a proof) has not started.

**Next steps.**
- **A grid trained to convergence:** constant learning rate; 500,000-step cap with plateau stopping; groups S₃, A₅, S₅; depths 1–6; training lengths 8–64; 10 seeds; plus width, head-count and positional-encoding controls. Its predictions are already registered: coverage predicts the frontier; both families occur; irreps follow the seed; acceptance under the irrep alignment; route selection; signature labels.
- **Compiling the two-triples program** into the same architecture by hand, and checking it exhaustively. The irrep-3 representation suggests a compact exact composition step.

---

## 14. Decisions and their reasons

| Decision | Reason |
|---|---|
| Fixed-length training instead of the curriculum | The curriculum made the frontier track training progress (section 2.3) |
| Frontier threshold 0.99, on a fixed in-distribution set | Separates competence from partial accuracy; in-distribution failure is a limit of the model, not of extrapolation |
| Interval-program grammar | Smallest space containing the scan construction and the irregular block programs listed in advance; makes coverage computable; enforces order |
| Probes and read maps only propose | Linear decodability is not use, and whole-vector patches are not variable-level |
| Changed-case IIA, specificity, matched random and shuffled controls, two batches | Each removes a way a wrong program could score well (section 3.4) |
| Acceptance at the frontier position | Coverage binds there; interior positions are redundant (section 5.6) |
| Thresholds unchanged after seeing data | Fixed in our co-author's preregistered plan before any group-model analysis |
| Calibration on compiled models | The only way to test the pipeline against ground truth; it caught the rank-rule flaw |
| Rank chosen by intervention on a separate split | Decodability is not causal sufficiency (section 3.5); the evaluation batches are never used to choose |
| Irrep alignments | Fixed by theory, not fitted; motivated by prior work on group composition |
| Irreps chosen per checkpoint, on fit data only | Models differ in their irrep, and the choice follows the seed (section 9) |
| Dropped-factor tests reported despite failing | Negative results bound what the program claims past the frontier |
| Post hoc hypotheses tested only on new input distributions | Keeps confirmatory evidence separate from the data that suggested it |
| S₃ and Z₂ included | Group contrast: theory predicts shortcuts for solvable and abelian groups |
| CPU-scale training (100,000 steps, few seeds) | No GPU was available. Results are labelled lower bounds, and a converged grid is registered |

---

## Appendix A. Predictions that failed

| Prediction | Outcome |
|---|---|
| A₅ two-layer models stay at or below 2^L + 1 in-distribution | One of six early runs reached 6; a small validation was not supported |
| Discovery rule picks "three pairs" or "two triples" for the first two-layer model past 2^L | Neither, under the registered rule (it also covered the last trained position); the causal test then supported two triples |
| Full position-dependent program for t = 0–5 | Rejected (8 of 24 tests; positions 3 and 4) |
| Dropped-factor one-hot failures past the frontier (two models) | Rejected: models answer correctly |
| Standard-representation (4-dimensional) alignment | Carries no signal for most models |
| Irrep "3" alignment accepts five confirmed routes | 1 of 5 |
| Irreps chosen per checkpoint accept the same five | 1 of 5 |
| Ridge alignment with decoding rank on compiled A₅ | Rejected the true variable: the rank-rule flaw |
| Window read as two separate factors (three-layer models) | Rejected |
| Heads {0, 1, 3} carry ≥ 0.90 of the anchor | 0.76 |
| Coverage within one position on every new seed past 2^L | Failed on the three-pairs model (three-part route) |
| Second two-triples model accepted under both alignments | Accepted under causal rank only (irrep IIA 0.89) |
| Past the frontier, the model blends its two routes' irrep representations | Rejected (agreement 0.16; logit correlation 0.08) |
| S₃ seed 1: the ridge-aligned contribution carries the counting program (G10) | Rejected: IIA 0.000–0.001, although the ridge directions decode it |
| S₃ seed 1: class-order shuffles move the output by ≤ half a matched control, at lengths 16 and 17 | Held at 16, failed at 17 (0.61 of control) |
| S₃ seed 1: the k = 2 shuffle moves the output by ≤ half the other references' shuffles | Failed at both lengths (0.94–0.76 of them) |
| DAS calibration on compiled A₅ Hillis–Steele (rank grid 1–8) | Rejected the true variable: the 60-valued pair needs rank up to 59 (ridge needed 60) |

## Appendix B. Reproducibility

- **Package:** `src/gwp`. It contains groups, model, training, evaluation, the program reference, and the analysis tools (probes, attention, dependency, patching, subspace alignments, irrep projectors). The Tracr calibration wrapper, including the compiled S₃ counting program, is in `src/gwp/calibration`. The S₃ program reference is `src/gwp/s3.py`; DAS is `src/gwp/analysis/das.py`.
- **Scripts** in `scripts/`:
  - discovery (probes, read maps, attention);
  - the frontier causal tests, one per alignment;
  - the two prospective tests (one-hot inputs and route selection);
  - signatures;
  - the component map;
  - the Tracr calibrations (interval programs; S₃ counting programs; DAS);
  - S₃: discovery (`s3_discover.py`), the counting-program causal test (`s3_g10.py`: ridge, class-mean and DAS alignments), shuffle tests (`s3_behavior.py`), and the exploratory diagnostics cited in the log (`scripts/s3_exploratory/`);
  - an exact reproduction of the earlier residual-state experiment.
- **Tests:** 91 pass (2 CUDA tests skipped on CPU).
- **Training configurations:** `configs/validation_cpu.yaml` and `configs/l2t8_seeds.yaml`. Every checkpoint is hashed in `artifacts/registry.jsonl`.
- **Log:** every registration and outcome, with seeds and file hashes, is in `docs/a2/experiment_log.jsonl`.
- **Environment:** analyses run on CPU (Apple M3) with Python 3.10, PyTorch 2.6 and NumPy 2.2. Tracr runs in a separate environment (Tracr pinned at 9ce2b8c, JAX 0.10.2).

## References

- Barrington, D. A. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in NC¹.
- Chughtai, B., Chan, L., & Nanda, N. (2023). A toy model of universality: reverse engineering how networks learn group operations.
- Li, B. Z., Guo, Z. C., & Andreas, J. (2025). (How) do language models track state?
- Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., & Zhang, C. (2023). Transformers learn shortcuts to automata.
- Merrill, W., & Sabharwal, A. (2023). The parallelism tradeoff: limitations of log-precision transformers.
- Lindner, D., et al. (2023). Tracr: compiled transformers as a laboratory for interpretability.
