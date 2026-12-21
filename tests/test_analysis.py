import numpy as np
import torch

from gwp.analysis.attention import argmax_keys, attention_by_key
from gwp.analysis.dependency import token_dependency
from gwp.analysis.probes import collect, fit_linear_probe, interval_products
from gwp.groups import get_group, prefix_products
from gwp.model import Transformer


def _model(L=2, n=60):
    torch.manual_seed(0)
    return Transformer(n + 1, n, d=32, L=L, H=4, d_mlp=64, max_T=16).eval()


def test_interval_products_match_prefix_products():
    tab, ident, _, _ = get_group("A5")
    x = np.random.default_rng(0).integers(0, 60, size=(50, 6))
    pre = prefix_products(x, tab, ident)
    for j in range(6):
        assert (interval_products(x, tab, ident, 0, j) == pre[:, j]).all()
    assert (interval_products(x, tab, ident, 3, 2) == ident).all()


def test_linear_probe_separates_linear_labels_and_not_random_ones():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=2000)
    X = np.eye(5)[y] * 3 + rng.normal(size=(2000, 5)) * 0.1
    assert fit_linear_probe(X[:1000], y[:1000], X[1000:], y[1000:], 5) > 0.99
    noise = rng.integers(0, 5, size=2000)
    assert fit_linear_probe(X[:1000], noise[:1000], X[1000:], noise[1000:], 5) < 0.4


def test_collect_drops_bos():
    m = _model()
    x = np.zeros((3, 7), dtype=np.int64)
    acts = collect(m, x, ["resid_post0", "attn_pat1"])
    assert acts["resid_post0"].shape == (3, 7, 32)


def test_attention_rows_are_distributions_and_causal():
    m = _model()
    x = np.random.default_rng(1).integers(0, 60, size=(8, 6))
    att = attention_by_key(m, x)
    assert att.shape == (2, 4, 6, 7)
    assert np.allclose(att.sum(-1), 1, atol=1e-5)
    for t in range(6):
        assert np.allclose(att[:, :, t, t + 2:], 0)
        assert all(-1 <= k <= t for k in argmax_keys(att, 1, t))


def test_dependency_is_causal_and_sees_own_token():
    m = _model()
    rng = np.random.default_rng(2)
    x = rng.integers(0, 60, size=(64, 6))
    dep = token_dependency(m, x, 60, ["resid_pre0", "resid_post1"], rng)
    emb = dep["resid_pre0"]
    assert np.allclose(np.triu(emb, 1), 0) and np.allclose(np.tril(emb, -1), 0)
    assert (np.diag(emb) > 0.5).all()
    assert np.allclose(np.triu(dep["resid_post1"], 1), 0, atol=1e-6)


def test_patching_identity_and_full_replacement():
    from gwp.analysis.patching import patched_predictions
    m = _model()
    rng = np.random.default_rng(3)
    xb, xs = rng.integers(0, 60, size=(2, 16, 6))
    with torch.no_grad():
        base = m(torch.cat([torch.full((16, 1), 60), torch.as_tensor(xb)], 1))[:, 1:].argmax(-1).numpy()
        src = m(torch.cat([torch.full((16, 1), 60), torch.as_tensor(xs)], 1))[:, 1:].argmax(-1).numpy()
    assert (patched_predictions(m, xb, xb, "resid_post0", [2]) == base).all()
    assert (patched_predictions(m, xb, xs, "resid_pre0", list(range(6))) == src).all()
    out = patched_predictions(m, xb, xs, "resid_post0", [3])
    assert (out[:, :3] == base[:, :3]).all()  # causal: earlier outputs untouched


def test_multi_source_patch_matches_single_source_patch():
    from gwp.analysis.patching import patched_predictions, patched_predictions_multi
    m = _model()
    rng = np.random.default_rng(4)
    xb, xs, xt = rng.integers(0, 60, size=(3, 16, 6))
    single = patched_predictions(m, xb, xs, "resid_post0", [1, 4])
    assert (patched_predictions_multi(m, xb, "resid_post0", {1: xs, 4: xs}) == single).all()
    a = patched_predictions_multi(m, xb, "resid_post0", {1: xs, 4: xt})
    b = patched_predictions_multi(m, xb, "resid_post0", {4: xt, 1: xs})
    assert (a == b).all()


def test_product_preserving_source_keeps_product_and_changes_tokens():
    from gwp.analysis.subspace import product_preserving_source
    tab, ident, _, _ = get_group("A5")
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(60)])
    rng = np.random.default_rng(5)
    x = rng.integers(0, 60, size=(500, 6))
    xs = product_preserving_source(x, (1, 3), tab, ident, inverse, rng)
    assert (interval_products(xs, tab, ident, 1, 3) == interval_products(x, tab, ident, 1, 3)).all()
    assert (xs[:, [0, 4, 5]] == x[:, [0, 4, 5]]).all()
    assert (xs[:, 1:4] != x[:, 1:4]).any(1).mean() > 0.95


def test_projected_patch_identity_and_full_projector():
    from gwp.analysis.patching import patched_predictions_multi
    from gwp.analysis.subspace import patched_predictions
    m = _model()
    rng = np.random.default_rng(6)
    xb, xs = rng.integers(0, 60, size=(2, 32, 6))
    eye, zero = np.eye(32), np.zeros((32, 32))
    full = patched_predictions(m, xb, [("resid_post0", 2, eye, xs)])
    assert (full == patched_predictions_multi(m, xb, "resid_post0", {2: xs})).all()
    with torch.no_grad():
        base = m(torch.cat([torch.full((32, 1), 60), torch.as_tensor(xb)], 1))[:, 1:].argmax(-1).numpy()
    assert (patched_predictions(m, xb, [("resid_post0", 2, zero, xs)]) == base).all()


def test_standard_rep_targets_are_a_homomorphism():
    from gwp.analysis.subspace import standard_rep_targets
    tab, ident, els, _ = get_group("A5")
    M = standard_rep_targets(np.arange(60), els).reshape(60, 5, 5) + 0.2  # back to permutation matrices
    rng = np.random.default_rng(0)
    for g, h in rng.integers(0, 60, size=(20, 2)):
        assert np.allclose(M[g] @ M[h], M[tab[g, h]])  # (g*h) applies g first, matching P_g P_h


def test_a5_isotypic_projectors_decompose_the_regular_representation():
    from gwp.analysis.subspace import A5_IRREP_DIMS, a5_isotypic_projectors
    tab, ident, els, _ = get_group("A5")
    E = a5_isotypic_projectors(tab, ident, els)
    assert np.allclose(sum(E.values()), np.eye(60), atol=1e-9)
    for k, P in E.items():
        assert np.allclose(P @ P, P, atol=1e-9)
        assert round(np.trace(P)) == A5_IRREP_DIMS[k] ** 2
    assert np.allclose(E["3"] @ E["3'"], 0, atol=1e-9)


def test_choose_rank_causally_picks_smallest_near_best():
    from gwp.analysis.subspace import choose_rank_causally
    curve = {1: 0.1, 4: 0.5, 16: 0.985, 32: 0.99, 59: 0.991}
    r, scores = choose_rank_causally(curve.get, list(curve))
    assert r == 16 and scores == curve


def test_a5_characters_satisfy_orthogonality():
    from gwp.analysis.subspace import A5_IRREP_DIMS, a5_character
    tab, ident, els, _ = get_group("A5")
    chis = {k: a5_character(tab, ident, els, k) for k in A5_IRREP_DIMS}
    for k, chi in chis.items():
        assert np.isclose(chi[ident], A5_IRREP_DIMS[k])
        for k2, chi2 in chis.items():
            assert np.isclose((chi * chi2).sum(), 60.0 if k == k2 else 0.0, atol=1e-8)
    # class function: constant on conjugacy classes
    inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(60)])
    g, h = 7, 31
    assert np.isclose(chis["3"][tab[tab[h, g], inv[h]]], chis["3"][g])
