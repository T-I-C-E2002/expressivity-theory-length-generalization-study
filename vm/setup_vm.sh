#!/usr/bin/env bash
# Set up gwp on a Linux CPU VM (x86_64 or aarch64) and check it. Safe to re-run.
#
#   sudo apt-get install -y git
#   git clone --branch q2-q3 https://github.com/T-I-C-E2002/expressivity-theory-length-generalization-study.git
#   bash expressivity-theory-length-generalization-study/vm/setup_vm.sh
#
# Installs tmux and Miniforge (into $CONDA_DIR, default ~/miniforge3), creates the conda
# environment `gwp` from vm/environment.yml, installs gwp in editable mode, checks the
# versions against the pins, runs pytest and a 20-run smoke sweep.
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "$HERE/.." && pwd)
CONDA_DIR=${CONDA_DIR:-$HOME/miniforge3}
ENV_NAME=gwp

[ "$(uname -s)" = Linux ] || { echo "setup_vm.sh is for Linux"; exit 1; }
ARCH=$(uname -m)   # x86_64 or aarch64; torch 2.6.0+cpu exists for both

echo "== 1. System packages (tmux)"
if ! command -v tmux >/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y tmux
fi

echo "== 2. Miniforge in $CONDA_DIR"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$ARCH.sh"
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
  rm -f /tmp/miniforge.sh
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

echo "== 3. Code in $REPO_DIR"
echo "branch $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD), commit $(git -C "$REPO_DIR" rev-parse --short HEAD)"
if [ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ]; then
  echo "warning: the checkout has uncommitted changes; runs will record it as dirty"
fi

echo "== 4. Conda environment '$ENV_NAME'"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env update -n "$ENV_NAME" -f "$HERE/environment.yml" --prune
else
  conda env create -f "$HERE/environment.yml"
fi
conda activate "$ENV_NAME"
# --no-deps: numpy, torch and pyyaml are already pinned by the environment.
pip install --no-deps -e "$REPO_DIR"

echo "== 5. Checks"
python - <<'EOF'
import os, sys
import numpy, torch, yaml
pins = {"python": ("3.10.17", sys.version.split()[0]),
        "numpy": ("2.2.4", numpy.__version__),
        "torch": ("2.6.0+cpu", torch.__version__),
        "pyyaml": ("6.0.2", yaml.__version__)}
bad = {k: v for k, v in pins.items() if v[0] != v[1]}
for k, (want, got) in pins.items():
    print(f"  {k:7s} {got:12s} {'ok' if want == got else 'EXPECTED ' + want}")
print(f"  cuda available: {torch.cuda.is_available()} (expected False)")
print(f"  OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} (expected 1)")
print(f"  cores: {os.cpu_count()} logical")
sys.exit(1 if bad else 0)
EOF
lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)" | sed 's/^/  /'
free -g | sed 's/^/  /'
df -h "$REPO_DIR" | sed 's/^/  /'

cd "$REPO_DIR"
pytest -q   # the CUDA tests skip on a CPU machine

echo "== 6. Smoke sweep (20 tiny runs, in a throwaway directory)"
SMOKE=$(mktemp -d)
python -m gwp.sweep configs/phase0_smoke.yaml --cpu-workers 8 --root "$SMOKE"
python -m gwp.sweep configs/phase0_smoke.yaml --root "$SMOKE" --verify
rm -rf "$SMOKE"

cat <<EOF

Done. In a new shell:
  source $CONDA_DIR/etc/profile.d/conda.sh && conda activate $ENV_NAME && cd $REPO_DIR
Measure the VM before launching (about an hour):
  python -m gwp.benchmark --device cpu --procs 1,22,44,66,88 --per-gpu 88 --sweep configs/phase1.yaml
Then: bash vm/run_phase1_vm.sh stageA   (see vm/README.md)
EOF
