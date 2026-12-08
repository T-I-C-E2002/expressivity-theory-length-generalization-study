"""After the base sweep, resume every unfinished model for more steps from its final frontier."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
tag_in = sys.argv[2] if len(sys.argv) > 2 else ""
tag_out = sys.argv[3] if len(sys.argv) > 3 else "_c1"
while subprocess.run(["pgrep", "-f", "xargs -P 2"], capture_output=True).returncode == 0:
    time.sleep(20)
jobs = []
for g in ["A5", "S3", "Z2"]:
    for L in [4, 3, 2, 1]:
        base = f"{g}_L{L}_d64_T64_s0{tag_in}"
        r = json.load(open(f"/home/claude/runs/{base}.json"))
        if r["break90"] >= 64 and r["Tcur_final"] >= 64:
            continue
        jobs.append(["python", "groups.py", "--group", g, "--L", str(L), "--steps", str(steps), "--lr", "1e-3",
                     "--init", base, "--Tcur0", str(r["Tcur_final"]), "--tag", tag_in + tag_out])
jobs.sort(key=lambda j: -int(j[5]))
def go(j):
    with open(f"/home/claude/runs/log_{j[3]}L{j[5]}{j[-1]}.txt", "w") as f:
        subprocess.run(j, stdout=f, stderr=subprocess.STDOUT)
with ThreadPoolExecutor(2) as ex:
    list(ex.map(go, jobs))
print("done", len(jobs))
