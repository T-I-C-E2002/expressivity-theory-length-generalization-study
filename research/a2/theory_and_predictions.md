# Theory and Falsifiable Predictions

## Scope

The project asks what algorithm a trained causal transformer actually uses to compute finite-group prefix products and whether that recovered algorithm predicts length-generalization failures.

Three objects must remain distinct:

\[
f(x): \text{the mathematical target},
\]

\[
T_\theta(x): \text{the numerical function implemented by one checkpoint},
\]

\[
P(x): \text{a candidate extracted symbolic program}.
\]

A construction proving that some transformer can compute `f` does not show that training found that construction. A program satisfying `P(x)=f(x)` does not show `P(x)=T_theta(x)`. High task accuracy does not identify an internal algorithm.

## Exact task

Let `G` be `Z2`, `S3`, or `A5`, with identity `e`. For a length-`n` input, define

\[
f_{G,n}(x)_t=x_0*x_1*\cdots*x_t,\qquad 0\le t<n.
\]

The variable-length task is the family

\[
f_G=(f_{G,n})_{n\ge 1}.
\]

For permutation groups, the repository represents `g` by `(g(0),...,g(m-1))` and defines

\[
(g*h)(i)=h(g(i)).
\]

Thus `g*h` means apply `g` first and then `h`. It is `h` composed with `g` in conventional function notation. The operation is associative but generally noncommutative. Re-parenthesization is valid; reordering is not.

The checkpoint emits logits, so define its discrete output by

\[
\widehat T_{\theta,n}(x)_t
=\operatorname*{argmax}_{g\in G}T_{\theta,n}(x)_{t,g}.
\]

Three separate measurements are required:

| Measurement | Quantity | Meaning |
|---|---|---|
| Program correctness | `Pr[P(x) != f(x)]` | Does the program solve the task? |
| Model error | `Pr[T_hat(x) != f(x)]` | Does the checkpoint solve the task? |
| Model-program disagreement | `Pr[P(x) != T_hat(x)]` | Does the program reproduce the checkpoint, including mistakes? |

## Candidate algorithms

### Sequential accumulation

The canonical finite-state recurrence is

\[
p_{-1}=e,\qquad p_t=p_{t-1}*x_t.
\]

Induction gives `p_t=x_0*...*x_t`. Computing all prefixes uses `O(n)` group multiplications and `O(n)` dependency depth. The state space contains only `|G|` elements, but finite state does not imply constant parallel depth.

Predictions of a literal sequential implementation:

- output `t` depends on every earlier token;
- a state intervention at `s` can affect all outputs `t>=s`;
- an unrolled feed-forward implementation requires depth growing with prefix length unless it uses a parallel shortcut;
- no intrinsic `2^L` coverage frontier follows from the recurrence.

### Balanced reduction

For a half-open interval, define

\[
R[a,b)=x_a*x_{a+1}*\cdots*x_{b-1},\qquad R[a,a)=e.
\]

For `a<m<b`, associativity gives

\[
R[a,b)=R[a,m)*R[m,b).
\]

The older left interval must remain the left operand. A balanced tree computes one interval in `O(log n)` depth and `O(n)` work. Separate balanced trees for all prefixes use `O(n^2)` work; a prefix-scan network shares intermediate products.

This proves that logarithmic-depth ordered computation is possible. It does not show that one attention layer computes an arbitrary group product or that a trained model discovers the tree.

### Hillis-Steele inclusive scan

The ordered doubling recurrence is

\[
h_0(t)=x_t,
\]

\[
h_{k+1}(t)=
\begin{cases}
h_k(t-2^k)*h_k(t), & t\ge 2^k,\\
h_k(t), & t<2^k.
\end{cases}
\]

The older block is the left operand. Reversing the operands is wrong for generic `S3` and `A5` inputs.

#### Window invariant

For every `k>=0`,

\[
h_k(t)=\prod_{j=\max(0,t-2^k+1)}^t x_j,
\]

with factors ordered from smaller to larger indices.

Proof by induction:

1. At `k=0`, `h_0(t)=x_t`, a width-one window.
2. If `t<2^k`, the existing window already begins at zero and the boundary rule preserves it.
3. If `t>=2^k`, `h_k(t-2^k)` and `h_k(t)` are adjacent ordered windows of width `2^k`.
4. Their product is the ordered width-`2^(k+1)` window ending at `t`.

After `L` stages,

\[
h_L(t)=f_{G,n}(x)_t\quad\text{when }t<2^L.
\]

For `t>=2^L`, the same truncated program computes only

\[
h_L(t)=x_{t-2^L+1}*\cdots*x_t.
\]

The exact prefix coverage of a pure `L`-stage scan is therefore `2^L` real tokens.

#### Work and depth

For `n>=2^(L-1)`, the number of abstract group multiplications is

\[
W(n,L)=\sum_{k=0}^{L-1}(n-2^k)=nL-(2^L-1).
\]

With `L=ceil(log2 n)`, Hillis-Steele has `O(n log n)` work and `O(log n)` depth. These are abstract group-operation counts. The repository's dense attention still has quadratic sequence-length cost per layer.

#### Structural dependency signature

An intermediate state `h_k(t)` can reach final states at

\[
u=t+q2^k,\qquad 0\le q<2^{L-k}.
\]

Equivalently, `u-t` is a nonnegative multiple of `2^k` smaller than `2^L`. This is a structural dependency. A particular intervention may have no observable effect because source and base values coincide or group products cancel.

#### Predicted post-frontier accuracy

Suppose inputs are independent and uniform in `G`, and the checkpoint exactly implements the truncated scan. For `t>=2^L`, write

\[
f(x)_t=a*b,\qquad h_L(t)=b,
\]

where `a` is the omitted prefix product. By cancellation,

\[
a*b=b\iff a=e.
\]

The omitted product is uniform, so

\[
\Pr[h_L(t)=f(x)_t]=\frac{1}{|G|}.
\]

The pure-scan prediction is exact accuracy through position `2^L-1`, followed by chance `1/2`, `1/6`, or `1/60`. A similar curve is not proof of the mechanism because other bounded-coverage programs can produce it.

### Configurable stride schedules

Consider

\[
h_{k+1}(t)=
\begin{cases}
h_k(t-s_k)*h_k(t), & t\ge s_k,\\
h_k(t), & t<s_k.
\end{cases}
\]

Let `O_k` be the ordered list of backward offsets represented at stage `k`. Then

\[
O_0=[0],
\]

\[
O_{k+1}=[s_k+o:o\in O_k]\mathbin{+\!+}O_k.
\]

The left list is older and must appear first. The unordered dependency set is

\[
D_L=\left\{\sum_{k=0}^{L-1}b_ks_k:b_k\in\{0,1\}\right\},
\]

but this set is insufficient: repeated offsets duplicate factors, gaps omit factors, and an incorrect order fails in noncommutative groups.

For example, strides `(2,1)` produce ordered offsets `[3,1,2,0]`. They cover `{0,1,2,3}` but multiply the middle factors in the wrong order. This is a useful `S3`/`A5` discriminator that would be invisible on many `Z2` examples.

For homogeneous two-input windows, exact contiguous doubling requires `s_k=2^k`. More general block-prefix programs remain possible if states have position-specific meanings rather than one homogeneous window meaning.

### Work-efficient scans and block schedules

Blelloch-style scans achieve `O(n)` work and `O(log n)` depth with distinct up-sweep and down-sweep phases. A causal transformer producing every prefix at every position does not map directly onto the standard in-place schedule, but work-efficient or anchor-based variants remain candidate mechanisms.

A learned model may instead:

- build adjacent products only at selected anchors;
- construct a prefix at one anchor and broadcast it downstream;
- compose unequal blocks;
- use different heads or MLPs for different positions;
- combine local group products with positional shortcuts.

Such programs must be inferred from position-specific causal states. They should not be forced into a uniform stride recurrence.

## Direct distinguishing inputs

### Truncated-scan counterexample

For a proposed coverage `C=2^L`, choose a position `t>=C`. Set all inputs to identity except `x_{t-C}=g` for a nonidentity `g`.

- True prefix: `f(x)_t=g`.
- Trailing-window scan: `P(x)_t=e`.

This gives a prospective counterexample before querying the model.

### Multiplication-order counterexample

Choose noncommuting `g,h` in `S3` or `A5`. Compare a program that produces `g*h` with one producing `h*g`. A minimal two-token input distinguishes operand reversal.

### Same-suffix pair

Construct two inputs with the same final `C` tokens but different earlier prefix products. A pure trailing-window program must produce the same output; the true prefix outputs differ.

### Same-product, different-token pair

Choose `(a,b)` and `(a',b')` with

\[
a*b=a'*b',\qquad (a,b)\ne(a',b').
\]

If a neural state is completely abstracted by the adjacent product, replacing one pair by the other after the abstraction point should leave downstream behavior unchanged. A changed output falsifies the claim that the patched neural state contains only that causal variable.

## Automata and circuit perspective

For every fixed finite group, prefix multiplication is a finite-state transduction whose recurrent state is the current product. The algebraic structure of the transition monoid still matters for parallel shortcuts.

| Group | Order | Abelian | Solvable | Mechanistic prior |
|---|---:|---:|---:|---|
| Z2 | 2 | Yes | Yes | Counting or commutative shortcut is plausible |
| S3 | 6 | No | Yes | Solvable-group shortcut is representable, but order remains observable |
| A5 | 60 | No | No; simple | Ordered logarithmic-depth or bounded block composition is the sharper prior |

Liu et al. construct polynomial-size `O(log n)`-depth transformer simulations for finite semiautomata and efficient constant-depth shortcuts for solvable semiautomata. Their barrier for non-solvable semiautomata is conditional on standard circuit-class separations. These are representability results for transformer families, not claims about the weights learned here.

Merrill and Sabharwal place appropriately bounded log-precision, constant-depth transformers in logspace-uniform `TC^0`. This asymptotic upper bound does not predict a numerical checkpoint frontier such as `2^L`, and it cannot be applied without matching its precision, uniformity, and component-complexity assumptions.

Sanford, Hsu, and Telgarsky relate transformer layers to rounds of Massively Parallel Computation under explicit resource assumptions. Their work makes parallel divide-and-conquer a natural possibility but does not establish Hillis-Steele states in these checkpoints.

## RASP and length-generalization formalisms

### RASP

RASP is a programming abstraction for transformer-style sequence computation. A RASP program and compiler provide a constructive existence result. They do not show that gradient training finds the compiled mechanism or that an independently trained checkpoint has the same internal variables.

### RASP-L

Zhou et al. introduce RASP-L and the RASP-Generalization Conjecture: transformers tend to length-generalize when a task has a short, uniform RASP-L solution and training rules out shorter spurious solutions. This is a qualitative conjecture supported by experiments, not a checkpoint-specific quantitative bound.

The paper's full text defines RASP-L in Section 3. It must not be described as absent merely because the abstract omits the formal language definition.

### C-RASP and Limit Transformers

Yang and Chiang introduce C-RASP and an equivalent temporal counting logic as a lower-bound language for future-masked soft-attention transformers with unbounded input size.

Huang et al. introduce Limit Transformers and characterize functions identifiable from sufficiently long inputs under an idealized inference scheme. The formal setting includes causal transformers with learnable absolute positional encodings, a norm-based regularizer, and restricted asymptotic behavior. Izzo et al. summarize additional finite-precision, periodicity, locality, and translation-invariance conditions used in the quantitative formulation.

The repository instead uses a fixed-width RoPE model trained with ordinary AdamW. Limit-Transformer results motivate questions but do not directly certify or predict these runs.

### Quantitative and non-computable bounds

Izzo, Nichani, and Lee derive quantitative simulation bounds for restricted one-layer finite-precision and two-layer infinite-precision Limit Transformers. Their bounds depend on quantities such as norms, vocabulary, precision, locality, periodicity, margins, and approximation error. They do not reduce to a function of repository depth alone.

Yang et al. show that general C-RASP at depth two has no computable worst-case length-generalization bound, while a positive fragment related to fixed-precision transformers has tight exponential worst-case length complexity. These are exact-learning results over strong input coverage, not guarantees from finite random SGD data.

Consequently, finite testing to a moderate length cannot prove arbitrary-length correctness for this repository's model.

## Falsifiable hypotheses

These are research hypotheses, not consequences of the cited theorems.

| ID | Hypothesis | Behavioral prediction | Internal prediction | Falsifier |
|---|---|---|---|---|
| H0 | No compact abstraction exists at the tested granularity | Multiple short programs match ordinary outputs but not errors/interventions | No stable semantic alignment attains high changed-case IIA | One compact program reproduces held-out outputs, failures, and interventions |
| H-SCAN | The checkpoint implements ordered Hillis-Steele | Frontier near `2^L`, then chance under uniform inputs | Width-`2^k` windows and stride-`2^k` causal dependencies | Reliable beyond-coverage behavior or low scan IIA with a faithful alternative |
| H-BLOCK | The checkpoint uses irregular block-prefix composition | Position-specific frontier rather than one uniform `2^L` cutoff | Different positions encode unequal segments and anchor prefixes | Uniform scan states and interventions explain all competent positions |
| H-Z2 | Z2 uses a count-derived shortcut | Prefix shuffling preserves predictions; no required `2^L` collapse | Count/parity variables are causally active; attention may be broad | Scan-specific causal signatures with weak count interventions |
| H-S3 | S3 uses a solvable-group shortcut | Order sensitivity remains, but the frontier need not equal `2^L` | Quotient/decomposition variables rather than only contiguous products | Exact scan variables and dependencies across seeds |
| H-A5 | A5 uses ordered bounded-coverage composition | Competent range grows with available composition stages | Older-left/newer-right block products are causally active | Robust far extrapolation with a causally faithful non-scan program |
| H-POS | The model uses a positional shortcut | Offset changes or unseen positions cause failures independent of algebra | Strong absolute/relative position dependence without stable group states | Position-randomized training and offset tests preserve the same mechanism |

## Evidence required for a mechanism claim

### Behavioral evidence

- Separate `P=f`, `T=f`, and `P=T` measurements.
- Exhaust inputs whenever the domain is tractable.
- Include errors, longer lengths, and adversarial algebraic inputs.
- Freeze candidate programs before held-out testing.

### Representational evidence

- Decode proposed intermediate variables by layer and position.
- Use held-out sequences and matched-complexity control labels.
- Avoid pooling positions when semantics differ by position.
- Treat decodability as hypothesis generation only.

### Causal evidence

- Patch only the aligned subspace when claiming a semantic-variable intervention.
- Report changed-case IIA separately from unchanged cases.
- Require base/source competence where the abstraction assumes correct states.
- Include same-value, wrong-position, wrong-layer, random-subspace, and shuffled-alignment controls.
- Test alternative programs that make different counterfactual predictions.

### Predictive evidence

- Derive a failure condition from the frozen program.
- Register a counterexample before evaluating the checkpoint.
- Test whether the model fails for the predicted causal reason.
- Preserve rejected predictions and revise the hypothesis explicitly.

## Theorem-to-project map

| Result | What it supports | What it does not imply here |
|---|---|---|
| Ordered Hillis-Steele invariant | Exact coverage and dependency predictions for that program | The model learned the program |
| RASP compilation | A supplied program can be represented by a compiled transformer | An ordinary trained model uses it |
| RASP-L conjecture | Qualitative prior about simple uniform programs and length generalization | A numerical failure length |
| Log-precision `TC^0` upper bound | Asymptotic limitation under precision/uniformity assumptions | Unconditional A5 failure at a specific length |
| Automata shortcuts | Group algebra can change available parallel constructions | SGD finds the construction |
| Transformer/MPC correspondence | Parallel depth is a meaningful resource | These layers implement a specific scan |
| Limit-Transformer identification | Eventual identifiability in an idealized formal class | Direct applicability to fixed RoPE/AdamW checkpoints |
| Izzo quantitative bounds | Training length can depend on norms, margins, precision, locality, and vocabulary | A depth-only frontier for this model |
| Yang non-computability result | No general finite bound exists for all C-RASP descriptions | No useful bound exists for a restricted extracted program |

## Primary references

- Hillis, W. D., and Steele, G. L. Jr. (1986). [Data Parallel Algorithms](https://doi.org/10.1145/7902.7903). Primary source for doubling-style scans.
- Weiss, G., Goldberg, Y., and Yahav, E. (2021). [Thinking Like Transformers](https://arxiv.org/abs/2106.06981). RASP.
- Merrill, W., and Sabharwal, A. (2023). [The Parallelism Tradeoff: Limitations of Log-Precision Transformers](https://arxiv.org/abs/2207.00729). Uniform `TC^0` upper bound under resource assumptions.
- Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., and Zhang, C. (2023). [Transformers Learn Shortcuts to Automata](https://arxiv.org/abs/2210.10749). Automata simulations and algebra-dependent shortcuts.
- Zhou, H., et al. (2024). [What Algorithms can Transformers Learn? A Study in Length Generalization](https://arxiv.org/abs/2310.16028). RASP-L and the RASP-Generalization Conjecture.
- Sanford, C., Hsu, D., and Telgarsky, M. (2024). [Transformers, Parallel Computation, and Logarithmic Depth](https://arxiv.org/abs/2402.09268). Transformer/MPC correspondence.
- Yang, A., and Chiang, D. (2024). [Counting Like Transformers: Compiling Temporal Counting Logic Into Softmax Transformers](https://arxiv.org/abs/2404.04393). C-RASP.
- Huang, X., et al. (2025). [A Formal Framework for Understanding Length Generalization in Transformers](https://arxiv.org/abs/2410.02140). Limit Transformers and asymptotic identifiability.
- Izzo, Z., Nichani, E., and Lee, J. D. (2025). [Quantitative Bounds for Length Generalization in Transformers](https://arxiv.org/abs/2510.27015). Quantitative bounds for restricted Limit Transformer settings.
- Yang, A., Bergstrasser, P., Zetzsche, G., Chiang, D., and Lin, A. W. (2026). [Length Generalization Bounds for Transformers](https://arxiv.org/abs/2603.02238). Non-computability for general C-RASP and bounds for a positive fragment.

## Current theoretical assessment

- **Established:** A pure `L`-stage ordered Hillis-Steele program has exact prefix coverage `2^L` and a precise dependency lattice.
- **Established:** Under independent uniform inputs, its post-frontier correctness is `1/|G|`.
- **Observed:** Archived A5 behavior has approximately chance-level tails and some local/block-product evidence.
- **Rejected:** Those observations alone establish Hillis-Steele.
- **Hypothesized:** A5 uses irregular ordered block composition more often than a literal uniform scan.
- **Open:** Which compact program best reproduces one reproducibly available checkpoint's ordinary and intervened behavior.
