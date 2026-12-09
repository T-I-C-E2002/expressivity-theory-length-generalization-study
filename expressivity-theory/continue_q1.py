"""Initialize unfinished Q1 runs from their final weights and train longer."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int, nargs="?", default=6000)
    parser.add_argument("tag_in", nargs="?", default="")
    parser.add_argument("tag_out", nargs="?", default="_c1")
    parser.add_argument(
        "--run-dir",
        default=str(Path(__file__).resolve().parent / "runs"),
    )
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    groups_script = Path(__file__).resolve().with_name("groups.py")
    jobs = []
    for group in ["A5", "S3", "Z2"]:
        for layers in [4, 3, 2, 1]:
            base = f"{group}_L{layers}_d64_T64_s0{args.tag_in}"
            result_path = run_dir / f"{base}.json"
            checkpoint_path = run_dir / f"{base}.pt"
            result = json.loads(result_path.read_text())
            if result["break90"] >= 64 and result["Tcur_final"] >= 64:
                continue
            jobs.append(
                (
                    group,
                    layers,
                    [
                        sys.executable,
                        str(groups_script),
                        "--group",
                        group,
                        "--L",
                        str(layers),
                        "--steps",
                        str(args.steps),
                        "--lr",
                        "1e-3",
                        "--init",
                        str(checkpoint_path),
                        "--Tcur0",
                        str(result["Tcur_final"]),
                        "--tag",
                        args.tag_in + args.tag_out,
                        "--run-dir",
                        str(run_dir),
                    ],
                )
            )
    jobs.sort(key=lambda item: -item[1])

    def run_job(job):
        group, layers, command = job
        log_path = run_dir / f"log_{group}L{layers}{args.tag_in + args.tag_out}.txt"
        with log_path.open("w") as output:
            subprocess.run(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run_job, jobs))
    print("done", len(jobs))


if __name__ == "__main__":
    main()
