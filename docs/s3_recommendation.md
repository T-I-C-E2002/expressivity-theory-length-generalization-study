# S₃: where we are and what to do next

*2026-12-22. For Begüm and Bartu. Details: Q2_Q3_PLAN.md section 6.8, paper_draft.md section 12, log entries `q2q3-s3-*` in docs/a2/experiment_log.jsonl.*

## Recommendation in one paragraph

Treat S₃ as the paper's solvable contrast, and claim only what the evidence supports:
- All three models split sign from rotation through separate components.
- One model (K5 seed 1) runs the textbook constant-depth shortcut, *parity then signed count*. Its contribution is causally localized and its coordinate system is identified, but it has not passed G10.
- The other two models (seeds 0, 2) reach a lower frontier with a different, distributed code that we have not yet identified.

Spend the next effort on three things, in this order:
1. take seed 1 through G10;
2. find the rotation variable of seeds 0 and 2, with path patching and neuron-level analysis, before any further alignment search;
3. set up Phase 1 so that S₃ answers the mechanism questions at scale.

## What is established

| Claim | Evidence | Strength |
|---|---|---|
| The sign is exact in-distribution and the errors are rotation errors | Errors keep the sign in 0.995–1.000 of cases up to t = 16 | Descriptive, all 3 models |
| Sign and rotation use separate components | One uniform layer-1 head: ablating it puts the sign at chance. One broad layer-2 head: ablating it puts the rotation at chance and the sign survives | Descriptive, all 3 models |
| No interval program | No contiguous product longer than one token decodable after layer 1 | Descriptive, all 3 models |
| Seed 1 runs PSC with reference k = 2 | DAS IIA 0.81–0.93 against random ≤ 0.07 and wrong-k DAS 0.29–0.37; class means agree (0.61–0.79 vs ≤ 0.01 and 0.18–0.31) | Registered; behavioral hypothesis (not G10) |
| Seeds 0 and 2 store the exact reflection count and spread each token's rotation over ~5 positions | Count linear ≥ 0.996; one-position patch 0.20–0.24, four positions 0.61–0.67 | Descriptive |
| Not count-token, not single-site c, not signed windows (seeds 0, 2) | Count-token registered and rejected (IIA ≤ 0.14) | Registered and exploratory |

Method findings worth keeping in the paper:
1. **Ridge (decoder) directions decoded the contribution perfectly and carried no effect.** So alignments must be encoder-side or causally trained, with the rank chosen causally.
2. **DAS needs a wrong-program control of the same capacity.** Ours (the wrong reference reflection) caps what DAS can fit at about 0.3.
3. **DAS cannot be calibrated on Tracr counting programs**, because discretising MLPs pass no gradient. It is calibrated on Tracr Hillis–Steele for S₃ only. On A₅ the rank grid has to reach the variable's full rank (about 59).

## What to do next

### 1. Seed 1 to G10 (CPU, about a day)

DAS fails G10 on two points:
- specificity at c@5 (0.92);
- the three-site joint patch (0.65–0.69).

Proposed, each registered on fresh seeds:
- **Score more sites (c@8–c@13).** c@10 already passes every per-variable criterion, so the early sites may simply be handled differently. If so, register the program for positions ≥ 8 only. The a2 rules already scope tests by position; this is the analogue of testing at the frontier.
- **Test the joint-patch failure for saturation.** Three contributions patched at once is a larger change to the averaged count. Compare the joint patch with three sequential single patches, and with two-site joint patches. If additivity fails only at large changes, the program needs a precision term, not a different variable.
- **Add the readout sign** (the parity counted in layer 2) with DAS. The ridge version was null.

### 2. Seeds 0 and 2: identify the variable first, then align (CPU, about two days)

More alignment search is not the right next step: single-site, multi-site, class-mean and DAS alignments have all failed. Instead:
- **Path patching of the broad layer-2 head.** Use a source that differs only in one token's rotation, and patch the head's values and its attention pattern separately. This decides whether the rotation reaches the output as an additive quantity or through attention weights.
- **Additivity test** (if values). Check whether the rotation at t is linear in the *sum* of that head's per-position values plus position t's local state. That would identify a telescoped contribution, cᵢ plus local terms that cancel.
- **Neuron tables for layer 1's MLP.** Tabulate each neuron as a function of (x_j, x_{j−1}, x_{j−2}, count) and decompose the tables over S₃'s irreps (Chughtai et al., 2023). Compare seed 1 with seeds 0 and 2 to see where the codes diverge.
- **Automated circuit discovery only as an edge map**, after a Tracr G5 calibration with the patching-based ACDC. It tells where, not what.

### 3. Phase 1 settings for S₃ (decisions for both of us; before launch)

- **Keep intermediate checkpoints** for S₃ runs, for example every 10,000 steps. Without them we cannot test whether the seed-0/2 mechanism is a stage on the way to seed 1's.
- **Register:**
  - the S₃ frontier is flat in depth for L ≥ 2;
  - L = 1 stays near 4;
  - every S₃ model with frontier ≥ 8 has a counting head whose ablation puts the sign at chance;
  - models whose layer-1 output depends on earlier tokens only through their sign have a single-site contribution and a higher frontier. This is checkable on every checkpoint from the token-dependency measure alone.
- **Add S₃ rows to the width and head-count grid** (currently A₅ only), to test "S₃'s frontier is set by counting precision, so width and heads matter and depth does not". This changes the grid, so it needs Bartu's agreement.
- **Continuing seeds 0 and 2 at a constant learning rate** would test convergence directly. It is training over 1,000 steps, so it needs approval.

### 4. Q3

PSC compiles exactly with Tracr (all length-6 inputs). For S₃, exactness at constant depth is limited only by counting precision. That makes S₃ the natural group for Q3's "exact at constant depth" claim: compile PSC at increasing lengths, and compare with the learned seed-1 model.

## What not to do

- Do not report an S₃ program as "extracted" until it passes G10. Seed 1 is a localized behavioral hypothesis.
- Do not use decoding-rank or ridge alignments for S₃ variables.
- Do not report DAS without the wrong-program control.
