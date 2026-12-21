import numpy as np
import pytest

from gwp.groups import get_group, prefix_products
from gwp.s3 import (class_shuffle, coordinates, k_shuffle, expected_after_patches, psc_output, psc_variables,
                    value_preserving_source, variable_value)

TAB, IDENT, ELS, SIGN = get_group("S3")


@pytest.mark.parametrize("k", [0, 1, 2])
def test_coordinates_are_a_normal_form(k):
    rot, ref, elem = coordinates(k)
    for g in range(6):
        assert elem[rot[g], ref[g]] == g
    assert np.array_equal(ref, SIGN)
    # r^a s^b * r^c s^d = r^{a + (-1)^b c} s^{b + d}
    for g in range(6):
        for h in range(6):
            a, b, c, d = rot[g], ref[g], rot[h], ref[h]
            assert TAB[g, h] == elem[(a + (-1) ** b * c) % 3, (b + d) % 2]


@pytest.mark.parametrize("k", [0, 1, 2])
def test_psc_equals_prefix_products(k):
    x = np.random.default_rng(k).integers(0, 6, size=(3000, 20))
    v = psc_variables(x, k)
    y = prefix_products(x, TAB, IDENT)
    assert np.array_equal(v["out"], y)
    assert np.array_equal(psc_output(v["c"], v["b"], k), y)


def test_psc_exhaustive_length_4():
    x = np.array(np.meshgrid(*[range(6)] * 4, indexing="ij")).reshape(4, -1).T
    for k in range(3):
        assert np.array_equal(psc_variables(x, k)["out"], prefix_products(x, TAB, IDENT))


def test_reference_choice_changes_c_only_through_signed_tokens():
    x = np.random.default_rng(0).integers(0, 6, size=(500, 10))
    v0, v1 = psc_variables(x, 0), psc_variables(x, 1)
    assert np.array_equal(v0["P"], v1["P"])
    assert not np.array_equal(v0["c"], v1["c"])
    # on rotation tokens (b = 0) the contributions agree
    m = v0["b"] == 0
    assert np.array_equal(v0["c"][m], v1["c"][m])


@pytest.mark.parametrize("k", [0, 1, 2])
def test_patch_c_matches_a_real_token_edit(k):
    """Patching c_i equals editing x_i to the token with the source's c_i and the base's b_i."""
    rng = np.random.default_rng(1)
    rot, ref, elem = coordinates(k)
    x, xs = rng.integers(0, 6, size=(2, 400, 8))
    i = 3
    vb, vs = psc_variables(x, k), psc_variables(xs, k)
    edit = x.copy()
    a_new = np.where(vb["Pex"][:, i] == 1, -vs["c"][:, i], vs["c"][:, i]) % 3
    edit[:, i] = elem[a_new, vb["b"][:, i]]
    assert np.array_equal(expected_after_patches(x, [("c", i, xs)], k), prefix_products(edit, TAB, IDENT))


@pytest.mark.parametrize("k", [0, 1, 2])
def test_patch_y_matches_a_real_token_edit(k):
    """Patching (c_i, b_i) equals editing x_i to the token giving the source's c_i and b_i."""
    rng = np.random.default_rng(2)
    rot, ref, elem = coordinates(k)
    x, xs = rng.integers(0, 6, size=(2, 400, 8))
    i = 2
    vb, vs = psc_variables(x, k), psc_variables(xs, k)
    edit = x.copy()
    a_new = np.where(vb["Pex"][:, i] == 1, -vs["c"][:, i], vs["c"][:, i]) % 3
    edit[:, i] = elem[a_new, vs["b"][:, i]]
    # editing b_i also flips Pex of later positions, so later c's change sign in the real edit;
    # the program patch keeps later c's, so they agree only at t = i
    assert np.array_equal(expected_after_patches(x, [("y", i, xs)], k)[:, i],
                          prefix_products(edit, TAB, IDENT)[:, i])


def test_parity_out_patch_changes_only_the_sign():
    rng = np.random.default_rng(3)
    x, xs = rng.integers(0, 6, size=(2, 300, 6))
    k = 0
    rot, ref, _ = coordinates(k)
    y0 = psc_variables(x, k)["out"]
    y = expected_after_patches(x, [("parity_out", 5, xs)], k)
    assert np.array_equal(y[:, :5], y0[:, :5])
    assert np.array_equal(rot[y[:, 5]], rot[y0[:, 5]])
    assert np.array_equal(ref[y[:, 5]], psc_variables(xs, k)["P"][:, 5])


def test_value_preserving_source():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 6, size=(300, 8))
    for kind in ["c", "y", "pex", "b"]:
        xs = value_preserving_source(x, kind, 5, 0, rng)
        assert np.array_equal(variable_value(kind, psc_variables(xs, 0), 5),
                              variable_value(kind, psc_variables(x, 0), 5))
        assert (xs != x).any(1).mean() > 0.99


def test_shuffles_keep_the_answer_and_the_right_counts():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 6, size=(500, 12))
    y = prefix_products(x, TAB, IDENT)[:, -1]
    xs = class_shuffle(x, rng)
    assert np.array_equal(prefix_products(xs, TAB, IDENT)[:, -1], y)
    for k in range(3):
        v, vs = psc_variables(x, k), psc_variables(xs, k)
        assert np.array_equal(v["P"], vs["P"])
        assert np.array_equal(np.sort(v["c"], 1), np.sort(vs["c"], 1))
    for k in range(3):
        xk = k_shuffle(x, k, rng)
        assert np.array_equal(prefix_products(xk, TAB, IDENT)[:, -1], y)
        v, vk = psc_variables(x, k), psc_variables(xk, k)
        assert np.array_equal(v["b"], vk["b"])
        assert np.array_equal(np.sort(v["c"], 1), np.sort(vk["c"], 1))
        other = psc_variables(xk, (k + 1) % 3)["c"]
        assert (np.sort(other, 1) != np.sort(psc_variables(x, (k + 1) % 3)["c"], 1)).any(1).mean() > 0.5


@pytest.mark.parametrize("k", [0, 1, 2])
def test_count_patch_flips_only_the_patched_rotation(k):
    rng = np.random.default_rng(6)
    x, xs = rng.integers(0, 6, size=(2, 2000, 10))
    i = 4
    vb, vs = psc_variables(x, k), psc_variables(xs, k)
    y0 = vb["out"]
    rot, ref, _ = coordinates(k)
    for pat in (False, True):
        y = expected_after_patches(x, [("N", i, xs)], k, parity_at_t=pat)
        flip = ((vs["N"][:, i] - vb["N"][:, i]) % 2 == 1) & (vb["a"][:, i] != 0)
        later = (y[:, i + 1:] != y0[:, i + 1:]).any(1)
        assert np.array_equal(later, flip)
        assert np.array_equal(ref[y[:, i + 1:]], ref[y0[:, i + 1:]])
        assert np.array_equal(y[:, :i], y0[:, :i])
        if pat:
            assert np.array_equal(ref[y[:, i]], vs["N"][:, i] % 2)
