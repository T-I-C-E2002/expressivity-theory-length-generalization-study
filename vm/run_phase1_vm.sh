#!/usr/bin/env bash
# Run Phase 1 (configs/phase1.yaml, unchanged) on a CPU VM, inside tmux.
#
#   bash vm/run_phase1_vm.sh stageA   # 48 A5 runs: the plan's stage A plus deep L4-6 checks
#   bash vm/run_phase1_vm.sh full     # every remaining run, slowest runs started first
#   bash vm/run_phase1_vm.sh status   # runs done / in progress / not started, and stop reasons
#   bash vm/run_phase1_vm.sh stop     # stop cleanly; active runs resume from their last checkpoint
#
# "full" starts two launchers with disjoint filters, so the width runs that take ~a week each
# start on day one instead of near the end. Never run two launchers on overlapping runs: both
# would resume the same run. This script refuses to start while any phase1 launcher is alive.
#
# Settings (environment variables): WORKERS (default: all logical cores), HEAVY_WORKERS
# (default 25, the best split for 88 workers in a simulation from CPU timings), CONDA_DIR,
# ENV_NAME. Run setup_vm.sh first.
set -eo pipefail

REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
CONDA_DIR=${CONDA_DIR:-$HOME/miniforge3}
ENV_NAME=${ENV_NAME:-gwp}
WORKERS=${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
HEAVY_WORKERS=${HEAVY_WORKERS:-25}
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
    *) echo "unknown filter $1" >&2; exit 2 ;;
  esac
}

activate() {
  # shellcheck disable=SC1091
  source "$CONDA_DIR/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  cd "$REPO_DIR"
}

launcher_running() { pgrep -f "gwp.sweep $SWEEP" >/dev/null; }

start() {  # start <window name> <filter name> <workers>
  local log="$REPO_DIR/artifacts/phase1_vm_$1.log"
  mkdir -p "$REPO_DIR/artifacts"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-window -t "$SESSION" -n "$1" "bash '$SELF' _launch '$2' '$3' '$log'"
  else
    tmux new-session -d -s "$SESSION" -n "$1" "bash '$SELF' _launch '$2' '$3' '$log'"
  fi
  echo "started '$1': $3 workers, filter '$2', log $log"
}

case "${1:-}" in
  filter)  # print a filter, e.g. to preview it: python -m gwp.sweep ... --dry-run --filter "$(bash vm/run_phase1_vm.sh filter heavy)"
    filter "$2" ;;
  _launch)  # internal: runs inside tmux
    activate
    python -m gwp.sweep "$SWEEP" --cpu-workers "$3" --filter "$(filter "$2")" 2>&1 | tee -a "$4"
    echo "launcher '$2' exited; press Enter to close"; read -r _ ;;
  stageA|full)
    if launcher_running; then
      echo "a phase1 launcher is already running; use 'status', or 'stop' first"; exit 1
    fi
    activate
    if [ "$1" = stageA ]; then
      start stageA stageA "$WORKERS"
    else
      [ "$HEAVY_WORKERS" -lt "$WORKERS" ] || { echo "HEAVY_WORKERS must be < WORKERS"; exit 1; }
      start heavy heavy "$HEAVY_WORKERS"
      start rest rest "$((WORKERS - HEAVY_WORKERS))"
    fi
    echo "attach with: tmux attach -t $SESSION   (detach: Ctrl-b d; windows: Ctrl-b n)" ;;
  status)
    activate
    python - <<'EOF'
import collections, glob, json
from pathlib import Path
import yaml
from gwp import sweep
runs = sweep.expand(yaml.safe_load(Path("configs/phase1.yaml").read_text()))
states = collections.Counter(sweep.run_state(Path("artifacts/sweeps/phase1/runs"), n) for n in runs)
print(f"phase1: {len(runs)} runs; done {states['done']}, started (running or interrupted) "
      f"{states['resume']}, not started {states['new']}")
# Only plateau-stopped runs count toward C0 and D1; budget-stopped runs are lower bounds.
stops = collections.defaultdict(collections.Counter)
for path in glob.glob("artifacts/sweeps/phase1/runs/*.json"):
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
EOF
    if launcher_running; then echo "launchers: running"; else echo "launchers: none running"; fi ;;
  stop)
    # SIGTERM makes each launcher stop its runs and register them as interrupted.
    pkill -TERM -f "gwp.sweep $SWEEP" && echo "sent stop; runs resume on the next start" \
      || echo "no launcher running" ;;
  *)
    sed -n 2,16p "$0"; exit 2 ;;
esac
