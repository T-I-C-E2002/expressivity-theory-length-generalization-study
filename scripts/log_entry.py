"""Append one entry to docs/a2/experiment_log.jsonl, with file hashes and git state.

Usage: python scripts/log_entry.py entry.json [--hash FILE ...]
The entry JSON supplies the content fields; this adds git_commit, dirty_files, file_sha256 and
environment. The log is append-only: never edit earlier lines.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entry", type=Path)
    ap.add_argument("--hash", nargs="*", default=[])
    args = ap.parse_args()
    entry = json.loads(args.entry.read_text())
    git = lambda *a: subprocess.check_output(["git", *a], cwd=REPO).decode()
    entry.setdefault("git_commit", git("rev-parse", "HEAD").strip() + " plus the uncommitted files in file_sha256")
    entry.setdefault("dirty_files", [l[3:] for l in git("status", "--porcelain").splitlines() if l])
    entry["file_sha256"] = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in args.hash}
    import numpy, torch
    entry.setdefault("environment", {"python": platform.python_version(), "numpy": numpy.__version__,
                                     "torch": torch.__version__, "backend": "CPU, one thread"})
    with open(REPO / "docs/a2/experiment_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print("logged", entry["experiment_id"], entry.get("entry_type", "registration"))


if __name__ == "__main__":
    main()
