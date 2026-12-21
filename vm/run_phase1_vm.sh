#!/usr/bin/env bash
# Run Phase 1 (configs/phase1.yaml, unchanged) on a CPU VM, inside tmux.
#
#   bash vm/run_phase1_vm.sh twelve     # the 12-hour block: 44 A5 runs, stopped after HOURS (11.5)
#   bash vm/run_phase1_vm.sh backfill   # optional, during twelve: 15 more runs on the cores that
#                                       # runs stopped on the plateau rule have freed
#   bash vm/run_phase1_vm.sh stageA     # 48 A5 runs: the plan's stage A plus deep L4-6 checks
#   bash vm/run_phase1_vm.sh full       # every remaining run, slowest runs started first
#   bash vm/run_phase1_vm.sh status     # runs done / in progress / not started, and stop reasons
#   bash vm/run_phase1_vm.sh frontiers [stage]   # per-run frontier c and steps (default: twelve)
#   bash vm/run_phase1_vm.sh stop       # stop cleanly; runs resume from their last checkpoint
#
# A stopped run keeps its checkpoint (written every 5,000 steps) and resumes under the same
# configuration, so the 12-hour block is the start of Phase 1, not a separate experiment.
# Never run two launchers on overlapping runs: both would resume the same run. The script
# refuses to start a stage while another launcher is running, except backfill, whose runs are
# disjoint from twelve's.
#
# Settings (environment variables): WORKERS (default 44: on the 88-core VM, throughput stops
# rising at about 44 processes), HEAVY_WORKERS (default 13, for `full`), HOURS (default 11.5,
# for `twelve`), CONDA_DIR, ENV_NAME. Run setup_vm.sh first.
set -eo pipefail

REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
CONDA_DIR=${CONDA_DIR:-$HOME/miniforge3}
ENV_NAME=${ENV_NAME:-gwp}
WORKERS=${WORKERS:-44}
HEAVY_WORKERS=${HEAVY_WORKERS:-13}
HOURS=${HOURS:-11.5}
SWEEP=configs/phase1.yaml
SESSION=phase1
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")

# Filters on run names. Kept here, not passed through tmux, to avoid quoting problems.
filter() {
  case "$1" in
    # 120 A5 width runs at d_mlp 4096 or d 128 / d_mlp 2048: each takes days.
    heavy) echo '_m4096_|_d128_m2048_' ;;
    # The other 1,710 runs. Together with heavy, exactly the 1,830 runs of phase1.yaml.
    rest) echo '^(?!.*(_m4096_|_d128_m2048_))' ;;
    # Plan stage A (30 runs) plus 18 deep runs that test whether L4-6 converge under 500k.
    stageA) echo '^A5_L[23]_d64_m512_T(8|16|32)_rope_c0_s[0-4]$|^A5_L[4-6]_d64_m512_T(32|64)_rope_c0_s[0-2]$' ;;
    # The 12-hour block, 44 A5 runs (plan section 5):
    #   depth at T 16: L1 seeds 0-1, L2-L5 seeds 0-4                    (22, P2)
    #   training length at L2 (T 8, 32) and L3 (T 32), seeds 0-4        (15, P1 with T 16)
    #   width at L2 T16: d_mlp 128 seeds 0-1, d_mlp 2048 seeds 0-2       (5)
    #   heads at L2 T16: H 8 seeds 0-1                                   (2)
    twelve) echo '^A5_L1_d64_m512_T16_rope_c0_s[01]$|^A5_L[2-5]_d64_m512_T16_rope_c0_s[0-4]$|^A5_L2_d64_m512_T(8|32)_rope_c0_s[0-4]$|^A5_L3_d64_m512_T32_rope_c0_s[0-4]$|^A5_L2_d64_m128_T16_rope_c0_s[01]$|^A5_L2_d64_m2048_T16_rope_c0_s[0-2]$|^A5_L2_d64_m512_T16_rope_c0_s[01]_H8$' ;;
    # 15 runs disjoint from twelve: A5 L4 T32 (P1 at L4), S3 and S5 at L2-3 T16; seeds 0-2.
    backfill) echo '^A5_L4_d64_m512_T32_rope_c0_s[0-2]$|^(S3|S5)_L[23]_d64_m512_T16_rope_c0_s[0-2]$' ;;
    *) echo "unknown filter $1" >&2; exit 2 ;;
  esac
}

activate() {
  # shellcheck disable=SC1091
  source "$CONDA_DIR/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  cd "$REPO_DIR"
}

launchers() { pgrep -af "gwp.sweep $SWEEP" || true; }
n_launchers() { launchers | grep -c . || true; }
stage_running() { launchers | grep -qF -- "--filter $(filter "$1")"; }

start() {  # start <window name> <filter name> <workers>
  local log="$REPO_DIR/artifacts/phase1_vm_$1.log"
  mkdir -p "$REPO_DIR/artifacts"
  window "$1" "bash '$SELF' _launch '$2' '$3' '$log'"
  echo "started '$1': $3 workers, filter '$2', log $log"
}

window() {  # window <name> <command>
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-window -t "$SESSION" -n "$1" "$2"
  else
    tmux new-session -d -s "$SESSION" -n "$1" "$2"
  fi
}

case "${1:-}" in
  filter)  # print a filter, e.g. to preview it: python -m gwp.sweep ... --dry-run --filter "$(bash vm/run_phase1_vm.sh filter heavy)"
    filter "$2" ;;
  _launch)  # internal: runs inside tmux
    activate
    python -m gwp.sweep "$SWEEP" --cpu-workers "$3" --filter "$(filter "$2")" 2>&1 | tee -a "$4"
    echo "launcher '$2' exited; press Enter to close"; read -r _ ;;
  twelve|stageA|full)
    if [ "$(n_launchers)" -gt 0 ]; then
      echo "a phase1 launcher is already running; use 'status', or 'stop' first"; exit 1
    fi
    if pgrep -f "gwp.benchmark" >/dev/null; then
      echo "the benchmark is still running; let it finish or stop it first"; exit 1
    fi
    activate
    case "$1" in
      twelve)
        start twelve twelve "$WORKERS"
        window timer "echo 'stopping all phase1 launchers after $HOURS h'; sleep ${HOURS}h && bash '$SELF' stop; echo 'press Enter to close'; read -r _"
        echo "all phase1 launchers stop after $HOURS h (tmux window 'timer'; close it to cancel)" ;;
      stageA) start stageA stageA "$WORKERS" ;;
      full)
        [ "$HEAVY_WORKERS" -lt "$WORKERS" ] || { echo "HEAVY_WORKERS must be < WORKERS"; exit 1; }
        start heavy heavy "$HEAVY_WORKERS"
        start rest rest "$((WORKERS - HEAVY_WORKERS))" ;;
    esac
    echo "attach with: tmux attach -t $SESSION   (detach: Ctrl-b d; windows: Ctrl-b n)" ;;
  backfill)
    if ! stage_running twelve || [ "$(n_launchers)" -ne 1 ]; then
      echo "backfill runs only alongside twelve, with no other launcher running"; exit 1
    fi
    active=$(pgrep -fc "gwp.train" || true)
    free=$(( WORKERS - active ))
    [ "$free" -ge 1 ] || { echo "no free slots: $active runs active, WORKERS=$WORKERS"; exit 1; }
    activate
    start backfill backfill "$free" ;;
  status|frontiers)
    activate
    STAGE_FILTER=""
    [ "$1" = frontiers ] && STAGE_FILTER=$(filter "${2:-twelve}")
    MODE=$1 STAGE_FILTER=$STAGE_FILTER python - <<'EOF'
import collections, glob, json, os, re
from pathlib import Path
import torch
import yaml
from gwp import sweep
run_dir = Path("artifacts/sweeps/phase1/runs")
runs = sweep.expand(yaml.safe_load(Path("configs/phase1.yaml").read_text()))
if os.environ["MODE"] == "status":
    states = collections.Counter(sweep.run_state(run_dir, n) for n in runs)
    print(f"phase1: {len(runs)} runs; done {states['done']}, started (running or interrupted) "
          f"{states['resume']}, not started {states['new']}")
    # Only plateau-stopped runs count toward C0 and D1; budget-stopped runs are lower bounds.
    stops = collections.defaultdict(collections.Counter)
    for path in glob.glob(str(run_dir / "*.json")):
        if path.endswith(".config.json"):
            continue
        with open(path) as f:
            result = json.load(f)
        if result.get("status") == "completed":
            stops[f"{result['group']} L{result['L']}"][result.get("stop_reason")] += 1
    print("finished runs by stop reason:" + ("" if stops else " none yet"))
    for cell in sorted(stops):
        counts = stops[cell]
        total = sum(counts.values())
        print(f"  {cell:7s} {total:4d} finished, {counts['budget'] / total:.0%} hit the 500k cap  {dict(counts)}")
else:
    # Frontier c on the fixed 2,048-sequence in-distribution set: the number of leading trained
    # positions with accuracy >= 0.99, from the run's latest evaluation. Unfinished runs give
    # interim values (lower bounds unless the run stopped on the plateau rule).
    regex = re.compile(os.environ["STAGE_FILTER"])
    print(f"{'run':40s} {'state':9s} {'step':>7s} {'c':>3s} {'since best':>10s}  accuracy at c-1, c, c+1")
    for name in sorted(n for n in runs if regex.search(n)):
        checkpoint = run_dir / f"{name}.pt"
        if not checkpoint.exists():
            print(f"{name:40s} not started")
            continue
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        T = saved["config"]["T"]
        if not saved["eval_log"]:
            print(f"{name:40s} {'running':9s} {saved['next_step']:7d}   (no evaluation yet)")
            continue
        acc = saved["eval_log"][-1]["pos_acc"][:T]
        c = next((i for i, a in enumerate(acc) if a < 0.99), T)
        state = saved["stop_reason"] or ("budget" if saved["next_step"] >= saved["config"]["steps"] else "running")
        if sweep.run_state(run_dir, name) == "done":
            state = json.loads((run_dir / f"{name}.json").read_text())["stop_reason"]
        near = " ".join(f"{acc[i]:.3f}" for i in range(max(0, c - 1), min(T, c + 2)))
        since = saved["next_step"] - saved["plateau"]["last_improved"]
        print(f"{name:40s} {state:9s} {saved['next_step']:7d} {c:3d} {since:10d}  {near}")
EOF
    echo "launchers running: $(n_launchers)" ;;
  stop)
    # SIGTERM makes each launcher stop its runs and register them as interrupted.
    pkill -TERM -f "gwp.sweep $SWEEP" && echo "sent stop; runs resume on the next start" \
      || echo "no launcher running" ;;
  *)
    sed -n 2,22p "$0"; exit 2 ;;
esac
