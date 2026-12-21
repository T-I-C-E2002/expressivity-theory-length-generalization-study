import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from groups import get_group, prefix_products, run  # noqa: E402
from length_evaluation import _batches, evaluate  # noqa: E402
from model_checkpoint import load_checkpoint_model, sha256  # noqa: E402


def _tiny_run(run_dir, group="Z2"):
    argv = [
        "--group", group, "--L", "1", "--d", "8", "--H", "2", "--dmlp", "16",
        "--T", "4", "--Ttest", "6", "--steps", "6", "--B", "4", "--lr", "0.01",
        "--seed", "7", "--curric", "0", "--warmup-steps", "2",
        "--eval-batches", "1", "--eval-batch-size", "8", "--run-dir", str(run_dir),
    ]
    return Path(train.train(train.parse_args(argv))["checkpoint"])


def test_batches_stream_complete_domain():
    domain = ((left, right) for left in range(2) for right in range(3))
    batches = list(_batches(domain, batch_size=4))
    assert [batch.shape for batch in batches] == [(4, 2), (2, 2)]
    np.testing.assert_array_equal(
        np.concatenate(batches),
        np.asarray([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]),
    )


def test_counts_match_running_every_input_directly(tmp_path):
    checkpoint_path = _tiny_run(tmp_path, group="S3")
    result = evaluate(checkpoint_path, lengths=[1, 2, 3], batch_size=5)
    assert result["checkpoint_sha256"] == sha256(checkpoint_path)
    assert result["group_size"] == 6

    model, _ = load_checkpoint_model(checkpoint_path)
    table, ident, _, _ = get_group("S3")
    for length in (1, 2, 3):
        x = np.array(list(itertools.product(range(6), repeat=length)))
        with torch.no_grad():
            correct = run(model, x).argmax(-1).numpy() == prefix_products(x, table, ident)
        r = result["lengths"][str(length)]
        assert r["sequences"] == 6 ** length and r["cells"] == 6 ** length * length
        assert r["correct_sequences"] == int(correct.all(axis=1).sum())
        assert r["position_accuracy"] == correct.mean(axis=0).tolist()
        wrong = len(x) - r["correct_sequences"]
        assert len(r["counterexamples"]) == min(wrong, 100)
