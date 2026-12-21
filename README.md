# expressivity-theory-length-generalization-study

Expressivity theory and length generalization for algorithms in small transformers, by Begum Cicekdag and Bartu Koksal.

This branch (`q2-q3`) is the organized codebase for concluding Q2 and starting Q3. The plan is [Q2_Q3_PLAN.md](Q2_Q3_PLAN.md); its section 11 says where each file from the old layout goes.

The earlier code, archived runs and the preregistered `research/a2` work stay on the `bartu-experiment` branch. Files are copied over from there only when a phase needs them.

## Layout

| Path | Contents |
|---|---|
| `src/gwp/` | The package: `groups` (task), `model`, `train`, `evaluate`, `reference` (Hillis–Steele and other reference programs), `sweep` (grid launcher and registry), `benchmark` |
| `tests/` | One test file per module |
| `configs/` | Sweep files: `phase0_smoke.yaml` (20 tiny runs), `phase1.yaml` (the Phase 1 grid, 1,830 runs) |
| `artifacts/` | Not in git: runs, sweeps, benchmarks, and `registry.jsonl` with the hash of every checkpoint and result |

## Setup

```bash
pip install -e ".[test]"      # or run everything with PYTHONPATH=src
pytest                        # CUDA tests run only where CUDA is available
```

## On a CPU VM

[vm/README.md](vm/README.md) sets up a Linux CPU machine (conda environment with the pinned versions, tests, smoke sweep) and runs Phase 1 in tmux, starting the multi-day width runs first.

## On Colab (one A100)

[notebooks/colab_a100.ipynb](notebooks/colab_a100.ipynb) runs the Phase 0 checks and Phase 1 in stages, saving everything to Google Drive so a disconnect only pauses it. Open it in Colab once `q2-q3` is on GitHub:
https://colab.research.google.com/github/T-I-C-E2002/expressivity-theory-length-generalization-study/blob/q2-q3/notebooks/colab_a100.ipynb

Without pushing, upload `notebooks/colab_a100.ipynb` to Colab, upload a zip made with `git archive --format=zip -o gwp-q2-q3.zip q2-q3` to Drive, and set `CODE_ZIP` in cell 1. Edit the notebook through `scripts/make_colab_notebook.py`.

## Phase 0 on an A100 machine

```bash
pytest                                                        # includes the CUDA resume and CPU-vs-GPU tests
python -m gwp.sweep configs/phase0_smoke.yaml --gpus 0 --per-gpu 8
python -m gwp.sweep configs/phase0_smoke.yaml --verify        # registry against disk
python -m gwp.benchmark --device cuda --gpu 0 --sweep configs/phase1.yaml
```

The benchmark prints the Phase 1 GPU-hour estimate and writes it to `artifacts/benchmarks/`. Pick `--per-gpu` for Phase 1 from its concurrency table, then:

```bash
python -m gwp.sweep configs/phase1.yaml --dry-run
python -m gwp.sweep configs/phase1.yaml --gpus 0,1,2,3 --per-gpu 8
```

Interrupting a sweep is safe: rerunning it skips finished runs and resumes the others from their last checkpoint.

## Training one model

```bash
python -m gwp.train --group A5 --L 2 --T 16 --curric 0 --steps 200000 \
    --eval-every 1000 --patience 20000 --device cuda
```

Run names are `<group>_L<L>_d<d>_m<dmlp>_T<T>_<pos>_c<curriculum>_s<seed><tag>`.
