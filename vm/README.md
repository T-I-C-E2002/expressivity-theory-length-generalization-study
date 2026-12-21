# Phase 1 on a CPU VM

Scripts for running `configs/phase1.yaml` (1,830 runs) on a Linux CPU machine, such as the
88-vCPU Google Cloud VM. Every run is single-threaded, so one run uses one core.

| File | Purpose |
|---|---|
| `environment.yml` | Conda environment `gwp`: Python 3.10.17, numpy 2.2.4, pyyaml 6.0.2, CPU-only torch 2.6.0 (the versions in the q2q3-phase1-001 registration); one thread per process |
| `setup_vm.sh` | Installs tmux and Miniforge, creates the environment, installs gwp, checks the pins, runs pytest and the 20-run smoke sweep |
| `run_phase1_vm.sh` | Starts Phase 1 in tmux (`stageA`, `full`), reports progress (`status`), stops cleanly (`stop`) |

## Steps

```bash
sudo apt-get install -y git
git clone --branch q2-q3 https://github.com/T-I-C-E2002/expressivity-theory-length-generalization-study.git
cd expressivity-theory-length-generalization-study
bash vm/setup_vm.sh
source ~/miniforge3/etc/profile.d/conda.sh && conda activate gwp

# Measure the VM (about an hour). Compare 44 and 88 processes to choose WORKERS.
python -m gwp.benchmark --device cpu --procs 1,22,44,66,88 --per-gpu 88 --sweep configs/phase1.yaml

WORKERS=88 bash vm/run_phase1_vm.sh stageA    # 48 A5 runs
bash vm/run_phase1_vm.sh status               # share of finished runs that hit the 500k cap
bash vm/run_phase1_vm.sh full                 # everything else
tmux attach -t phase1                         # watch; Ctrl-b d detaches, Ctrl-b n next window
```

- **Stage A** is the plan's 30-run D1 preview (A₅ L2–3, T 8/16/32, seeds 0–4) plus 18 runs at
  A₅ L4–6, T 32/64, seeds 0–2. The deep runs are the likeliest to hit the cap, and the time
  the whole sweep takes depends on them.
- **Full** starts two launchers with disjoint filters: 120 A₅ width runs (d_mlp 4096, or
  d 128 with d_mlp 2048), which take days each, on `HEAVY_WORKERS` (default 25) workers, and
  the other 1,710 runs on the rest. Without the split, the launcher reaches the width runs
  last and they set the finish time.
- Runs already finished are skipped, and interrupted runs resume from their last checkpoint
  (every 5,000 steps). After a preemption or `stop`, run `full` again.
- The script refuses to start while a Phase 1 launcher is running: two launchers on the
  same runs would both resume the same run.

## How long

A rough estimate before the benchmark, from the CPU validation runs on an M3:
seconds/step ≈ 3.2 + 4.5·L + 0.96·L·T ms at d 64 / d_mlp 512, with a hyperthreaded
vCPU taken as 1.0–1.6× slower per process. On 88 workers with the default split:

| Average steps per run | Wall-clock time |
|---|---|
| 500k (every run hits the cap) | 19–30 days |
| 200k | 8–12 days |
| 100k | 4–6 days |

The slowest single runs (A₅ L3 T32, d 128, d_mlp 4096) take 7–12 days at the full budget
whatever the number of workers. Replace these numbers with the benchmark's.

## Notes

- RAM: a run uses about 0.3–0.4 GB, so 88 runs need roughly 30–45 GB. Disk: allow 30 GB.
- Runs on the VM are not bit-identical to runs on another processor (different BLAS). Keep
  all of Phase 1 on one machine type and record the machine in the log.
