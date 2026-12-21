import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from groups import get_group, prefix_products, run, sample  # noqa: E402
from model_checkpoint import load_checkpoint_model, sha256  # noqa: E402


def _tiny_run(run_dir):
    argv = [
        "--group", "S3", "--L", "1", "--d", "8", "--H", "2", "--dmlp", "16",
        "--T", "4", "--Ttest", "6", "--steps", "6", "--B", "4", "--lr", "0.01",
        "--seed", "7", "--curric", "0", "--warmup-steps", "2",
        "--eval-batches", "2", "--eval-batch-size", "8", "--run-dir", str(run_dir),
    ]
    return train.train(train.parse_args(argv))


def test_loaded_model_reproduces_the_final_evaluation(tmp_path):
    result = _tiny_run(tmp_path)
    model, checkpoint = load_checkpoint_model(result["checkpoint"])
    assert not model.training
    assert checkpoint["next_step"] == 6

    # Redo train.py's final evaluation with the loaded model.
    config = checkpoint["config"]
    table, ident, _, _ = get_group(config["group"])
    rng = np.random.default_rng(config["eval_seed"])
    accuracies = []
    with torch.no_grad():
        for _ in range(config["eval_batches"]):
            x = sample(config["eval_batch_size"], config["Ttest"], len(table), rng)
            y = torch.from_numpy(prefix_products(x, table, ident))
            accuracies.append((run(model, x).argmax(-1) == y).float().mean(0).numpy())
    assert np.mean(accuracies, 0).tolist() == result["pos_acc"]


@pytest.mark.parametrize(
    "saved", [{"schema_version": 1, "model_state": {}}, {"weight": torch.zeros(1)}, [1, 2]]
)
def test_other_files_are_refused(tmp_path, saved):
    path = tmp_path / "other.pt"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="schema-2 checkpoint"):
        load_checkpoint_model(path)


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "bytes.bin"
    path.write_bytes(b"abc" * 1_000_000)
    assert sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
