# A2, Questions 1–2: group word problems in small transformers

CPU-only PyTorch code for the experiments in the write-up. Group training writes to
`expressivity-theory/runs/` by default; use `--run-dir` to select another artifact directory.

## Reproduce

```bash
# calibration (about 13 min on one core)
python modadd.py 0

# Q1 sweep: 3 groups x depth 1..4, then resume each model for 6000 more steps
python groups.py --group A5 --L 3 --steps 4000 --lr 2e-3
python continue_q1.py 6000          # initializes continuation runs from final weights
python majority.py --L 2 --T 64 --Ttest 256 --steps 3000
python plot_q1.py _c1

# Q2 analyses (model names are the run names in ../runs)
python analyze_groups.py A5_L2_d64_T64_s0
python q2_a5_l2.py
python probe_prefix_by_pos.py A5_L2_d64_T64_s0 A5_L3_d64_T64_s0_c1 A5_L4_d64_T64_s0_c1
python probe_segments.py A5_L3_d64_T64_s0_c1 A5_L4_d64_T64_s0_c1
python iia_schedules.py
python z2_counting.py Z2_L2_d64_T64_s0 Z2_L4_d64_T64_s0_c1
```

## Conventions

- A BOS token is prepended (`groups.run`); hooked activations have T+1 positions, and real position t is index t+1.
- Position t is 0-indexed; the prefix at position t has length t+1. `break99` is the number of leading
  positions with accuracy at least 99%, which equals the longest prefix length handled.
- Product convention: (g*h)(i) = h[g[i]], i.e. apply g first.
- Run names: `<group>_L<depth>_d<width>_T<train length>_s<seed>`; `_c1` = resumed for 6000 more steps.

## Checkpoints

`groups.py` interprets `--steps` as the total number of optimizer updates. Its `.pt` checkpoint
contains model, optimizer, learning-rate schedule, curriculum, NumPy training RNG, PyTorch RNG,
resolved configuration, and Git state. Use `--stop-after K` to create an intentional partial run
and `--resume /path/to/run.pt` with the same training configuration to continue it exactly.
Evaluation uses a separate deterministic RNG stream. Existing artifacts are not overwritten unless
`--overwrite` is supplied explicitly.
