# Q3 plan: make a model exact, and prove it

Written 2026-12-21. It expands section 7 of [Q2_Q3_PLAN.md](Q2_Q3_PLAN.md) and replaces it once Begüm and Bartu agree. Step 1 (section 4) was approved by Bartu on 2026-12-21; the rest is a proposal.

Q3 does not wait for Phase 1. Phase 1 decides C0, whether the architecture sets the frontier. Q3 needs one checkpoint whose program is validated at its frontier, and K2 (`A5_L2_T8_s0`, anchor [0,2] + window [3,5], G10 strong at t = 5 under three alignments) already qualifies.

## 1. What "exact" means here

| Target | Possible? | Why |
|---|---|---|
| A₅, fixed depth, all lengths | No, unless TC⁰ = NC¹ | A₅'s word problem is NC¹-complete (Barrington 1989); fixed-depth, log-precision transformers are in TC⁰ (Merrill & Sabharwal 2023). |
| Any group, fixed weights, all lengths, fixed margin | No for soft attention | Softmax weight on one source falls with length unless the score margin grows like log T. An all-lengths theorem holds only for an idealized model: hard attention, or temperature scaled with log T. |
| A₅, looped model with ⌈log₂ n⌉ iterations, idealized attention | Yes, by induction | Hillis–Steele. The construction is known (e.g. Liu et al. 2023); what would be new is deriving it from a learned model. Optional (section 7). |
| A₅, a model derived from a learned checkpoint, all inputs up to length N | Yes | The main target. For an anchor-and-window program N is its coverage, because coverage is finite at fixed depth. |

So the claims are about **bounded** exactness: every input of length ≤ N, with N tied to the program's coverage.

## 2. Claims

| ID | Claim | Falsifier |
|---|---|---|
| C5a | Exhaustive checks give the exact domain of a learned checkpoint: the largest N at which K2 makes no errors, and every error at N + 1. | None. This is a measurement. It anchors C5b and C5c. |
| C5b | **Minimal repair.** Replacing only K2's composition step at the frontier (decode the product from the aligned subspace, write back a clean encoding), while keeping its learned attention, makes K2 exact up to P's coverage (length 6) and not at length 7. | The repaired model has errors at length ≤ 6, or is exact at length 7. Either refutes "P is what limits K2". |
| C5c | **Certificate from P.** A proof that uses P as its invariant certifies the repaired model up to length 6, at a cost of about 60⁴ cases against 60⁶ for brute force, and cannot certify length 7. | The certificate is vacuous at length ≤ 6, or the bound needs brute-force cost. |
| C5d | **Training to exact** (optional). A training change gives a model with no errors on the exhaustive domain, without editing weights. | No variant removes the in-coverage errors. |

C5b and C5c are the strongest tests of P available. If the program is right, the repair stops at its coverage, and the proof derived from it is much shorter than brute force (the proof-length view of Gross et al. 2024: a better explanation gives a shorter proof).

A trap to avoid: replacing the whole model with the extracted program is exact but says nothing, because it is just the multiplication table. Claims are about the **smallest** edit that makes the model exact.

## 3. Proof costs

Outputs are causal, so checking every input of length N checks every position < N. The cost is about 60^N one-token steps:

| N | Sequences | K2 on this laptop (≈ 4 × 10⁴ seq/s, measured 2026-12-21) |
|---|---|---|
| 4 | 1.3 × 10⁷ | 5–7 min |
| 5 | 7.8 × 10⁸ | 5.5–7 h |
| 6 | 4.7 × 10¹⁰ | ≈ 14 days; needs prefix caching or a GPU |
| 7 | 2.8 × 10¹² | out of reach by brute force |

The structural certificate for K2 at t = 5 enumerates (anchor product, window tokens) = 60 × 60³ = 1.3 × 10⁷ cases, plus 60³ to certify the anchor. That is about 3,600 times fewer than brute force at length 6.

## 4. Step 1: exhaustive check of K2 at lengths 4 and 5 (approved)

**Approval.** Bartu approved this step on 2026-12-21 (relayed by Begüm). It is the exhaustive A₅ length-4 evaluation that a2's compute policy reserves for approval, plus length 5. Logged as `q3-k2-exhaustive-001`.

**Checkpoint.** `artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt` (K2). Its hash is in the log entry.

**What is already known.** On the 2,048-sequence validation set, positions 0–3 had no errors and position 4 had one. So length 5 is already known **not** to be exact. The open question is length 4. Length 5 is for counting and locating the errors at position 4, which are the target for C5b and C5d.

**Procedure.** `scripts/exhaustive_check.py`, using a new module `src/gwp/exhaustive.py`:
- vectorized enumeration of the domain in lexicographic chunks, with the count asserted at the end;
- per position: error count, and the smallest logit margin (correct logit minus the best other logit) over correct cells;
- every wrong cell saved to an `.npz` file (input, position, target, prediction);
- float32 on CPU. A clean exhaustive pass proves the float32 model on this machine only. For a portable certificate, the smallest margin must exceed a float error bound, checked in float64 (section 6).

**Predictions** (registered before the run):
- P1. Positions 0–2: no errors over the length-4 domain.
- P2. Position 3: accuracy ≥ 0.999 over the length-4 domain.
- P3. Position 4: accuracy over the length-5 domain in [0.997, 0.99999].
- P4. If there are at least 50 errors at position 4, at least half are near misses in irrep 3: g⁻¹·truth is in the class with χ₃ = φ (12 elements; chance 0.20), as past the frontier in `q2q3-error-geometry-001`.

**Decisions.**
- Length 4 exact → K2 is exact on all inputs of length ≤ 4, with an exhaustive trace and a margin. That is the first C5a result.
- Errors at positions ≤ 3 → they become the first repair target, and N for K2 drops to the last error-free length.
- The position-4 errors are the input set for step 2 (C5b) and for the targeted data in C5d.

## 5. Step 2: minimal repair of K2 (to register after step 1)

- Use the G10 alignments from Phase 2a: the irrep-3 subspace (rank 9) and the ridge subspace (rank 32).
- At the anchor (position 2, after layer 1) and the window (position 5), project the residual onto the aligned subspace, decode the product, and write back the clean encoding for that product (the class mean over a discovery split).
- Inside the frontier, positions 3 and 4 read redundant, overlapping sources. Repair what P names first; if errors remain, report which reads caused them.
- Check the repaired model exhaustively at lengths 4 and 5, then sample at 6 and 7. At length 6 the structural certificate stands in for brute force.

## 6. Step 3: the structural certificate (design note first)

Ingredients for "exact up to length 6":
1. **Finite composition steps.** After repair, the anchor's encoding is a function of the product, so each composition step has a finite input set: 60 × 60³ cases at t = 5. Each is checked with a logit margin.
2. **Attention routing.** Bound the attention weight on sources P does not read, over every input of length ≤ 6. This is where Gross et al.'s pessimization over non-attended tokens applies.
3. **Floats.** Recheck margins in float64 and bound float32 rounding, or use interval arithmetic in the checker.

The risk is what Gross et al. call compounding structureless noise. Without the repair, the anchor's residual varies with the input even when the product is fixed. Bounding that variation, plus leakage through LayerNorm, can make the bound vacuous. The repair removes that variation by construction, which is why step 2 comes before step 3.

Positions 0–4 are covered by brute force (step 1). The structural certificate is needed only at t = 5 and beyond.

## 7. Optional routes

- **C5d, train to exact.** Inside coverage the errors look like rare edge cases. Quirke et al. reach six nines on addition by enriching the training data with rare cases. Try enrichment with step 1's error set, a margin loss, and auxiliary losses on P's intervals. Six nines is not exact: about 780 errors over the 60⁵ length-5 inputs. Only an exhaustive check decides.
- **Reuse of a certified block.** Insert a certified K2 into a model one layer deeper and train it to extend coverage. Quirke et al. found that reused circuits become polysemantic and that freezing them costs accuracy. Either breaks a certificate, so this is a test of whether a certificate survives reuse.
- **Looped Hillis–Steele for all lengths.** A weight-shared layer, iterated ⌈log₂ n⌉ times. The induction step is one finite check, but it holds for all n only with idealized attention (section 1). For the paper, at most a remark.

## 8. Governance

- a2's rules apply: register before running, append-only log, hashes for checkpoints and scripts, explicit denominators.
- Step 1 is approved. Steps 2 and 3 are registered separately before they run.
- New code: `src/gwp/exhaustive.py` and `scripts/exhaustive_check.py`, with a test that it agrees with `gwp.evaluate` on a small domain.
