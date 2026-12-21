import sys
from pathlib import Path

import numpy as np
import torch


MODEL_CODE = Path(__file__).resolve().parents[3] / "expressivity-theory"
sys.path.insert(0, str(MODEL_CODE))

from a5_residual_experiment import build_interventions  # noqa: E402
from a5_residual_experiment import build_partition_manifest  # noqa: E402
from a5_residual_experiment import fit_candidate_projector  # noqa: E402
from a5_residual_experiment import patched_logits  # noqa: E402
from a5_residual_experiment import validate_partition_manifest  # noqa: E402
from groups import get_group, run  # noqa: E402
from model import Transformer, cache_hooks  # noqa: E402


def _manifest(tmp_path):
    table, _, _, _ = get_group("A5")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"partition-test-checkpoint")
    return table, build_partition_manifest(
        table, checkpoint, "a2-a5-resid-pre1-test"
    )


def test_partition_manifest_is_balanced_disjoint_and_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr("a5_residual_experiment._git_revision", lambda: "test-commit")
    table, first = _manifest(tmp_path)
    _, second = _manifest(tmp_path)
    validate_partition_manifest(first, table)
    assert first == second
    assert first["summary"]["discovery"] == {
        "factorizations": 1800,
        "contexts": 30,
    }
    assert first["summary"]["causal_evaluation"] == {
        "factorizations": 600,
        "contexts": 10,
    }


def test_interventions_use_only_causal_records_and_correct_order(tmp_path, monkeypatch):
    monkeypatch.setattr("a5_residual_experiment._git_revision", lambda: "test-commit")
    table, manifest = _manifest(tmp_path)
    main, same = build_interventions(manifest, table)
    causal_pairs = {
        (record["left"], record["right"])
        for record in manifest["factorizations"]["causal_evaluation"]
    }
    causal_contexts = set(manifest["contexts"]["causal_evaluation"])
    assert len(main) == 60 * 59
    assert len(same) == 60 * 10
    for record in main:
        assert tuple(record["base"][:2]) in causal_pairs
        assert tuple(record["source"][:2]) in causal_pairs
        assert record["base"][2] in causal_contexts
        assert record["source"][2] in causal_contexts
        assert record["expected"][1] == record["source_product"]
        assert record["expected"][2] == table[
            record["source_product"], record["base"][2]
        ]
        assert {index for index, (a, b) in enumerate(zip(
            record["symbolic_base"], record["expected"]
        )) if a != b} == {1, 2}


def test_selected_projector_is_symmetric_idempotent_and_reports_rank():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(180, 8))
    labels = np.repeat(np.arange(6), 30)
    x[:, :2] += np.eye(6, 2)[labels] * 3
    fit = fit_candidate_projector(
        x[:120],
        [labels[:120]],
        x[120:],
        [labels[120:]],
        {"regularization_grid": [1e-4], "rank_grid": [1, 2, 4]},
    )
    projector = fit["projector"]
    np.testing.assert_allclose(projector, projector.T, atol=1e-10)
    np.testing.assert_allclose(projector @ projector, projector, atol=1e-10)
    assert round(np.trace(projector)) == fit["selected"]["rank"]


def test_projected_patch_recomputes_descendants_and_noop_is_exact():
    torch.manual_seed(0)
    model = Transformer(
        vocab=7, n_out=6, d=8, L=2, H=2, d_mlp=12, max_T=8, pos="rope"
    ).eval()
    base = np.array([[1, 2, 3], [2, 3, 4]], dtype=np.int64)
    source = np.array([[4, 5, 0], [1, 0, 2]], dtype=np.int64)
    hooks, cache = cache_hooks(["resid_pre1"])
    with torch.no_grad():
        run(model, torch.from_numpy(source), hooks)
    source_vectors = cache["resid_pre1"][:, 2].numpy()
    identity = np.eye(8)
    patched = patched_logits(
        model, base, source_vectors, "resid_pre1", 1, identity, batch_size=2
    )

    def direct_patch(residual):
        residual = residual.clone()
        residual[:, 2] = torch.from_numpy(source_vectors)
        return residual

    with torch.no_grad():
        direct = run(model, torch.from_numpy(base), {"resid_pre1": direct_patch}).numpy()
    np.testing.assert_allclose(patched, direct, rtol=0, atol=2e-7)

    base_hooks, base_cache = cache_hooks(["resid_pre1"])
    with torch.no_grad():
        clean = run(model, torch.from_numpy(base), base_hooks).numpy()
    noop = patched_logits(
        model,
        base,
        base_cache["resid_pre1"][:, 2].numpy(),
        "resid_pre1",
        1,
        identity,
        batch_size=2,
    )
    np.testing.assert_allclose(noop, clean, rtol=0, atol=0)
