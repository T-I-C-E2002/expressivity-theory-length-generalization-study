# Exploratory S₃ diagnostics

Small scripts behind the exploratory entries `q2q3-s3-discovery-002` to `-005` and the follow-up in `q2q3-s3-k5s1-psc-001` (docs/a2/experiment_log.jsonl). They use discovery seeds only (31000–31999) and are not confirmatory tests. Run from the repository root with `PYTHONPATH=src`.

| Script | Log entry | What it measures |
|---|---|---|
| `align_probe.py` | q2q3-s3-k5s1-psc-001 (follow-up) | class-mean alignment of c on seed 1 |
| `ln_probe.py` | q2q3-s3-discovery-002 | c and Pex after LayerNorm and in layer-2 values (seeds 0, 2) |
| `spec_fail.py` | q2q3-s3-discovery-003 | what the seed-1 specificity failures change; c rule vs (c, b) rule |
| `sub_content.py` | q2q3-s3-discovery-003 | what the rank-2 class-mean subspace holds |
| `das_dbg.py` | q2q3-s3-discovery-004 | DAS loss on the soft Tracr PSC compile |
| `win_probe.py` | q2q3-s3-discovery-004 | signed-window sums after layer 1 |
| `multi_patch.py` | q2q3-s3-discovery-005 | whole-vector patches over several positions |
