import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groups import get_group, prefix_products, run, sample  # noqa: E402

SIZES = {"Z2": 2, "S3": 6, "A5": 60, "S5": 120}


@pytest.mark.parametrize("name", SIZES)
def test_table_is_a_group(name):
    tab, ident, els, sign = get_group(name)
    n = SIZES[name]
    assert tab.shape == (n, n) and len(els) == n == len(sign)
    assert els[ident] == tuple(range(len(els[0])))
    assert (tab[ident] == np.arange(n)).all() and (tab[:, ident] == np.arange(n)).all()
    # every row and column is a permutation: closure plus unique inverses
    assert (np.sort(tab, axis=0) == np.arange(n)[:, None]).all()
    assert (np.sort(tab, axis=1) == np.arange(n)[None, :]).all()
    a = np.arange(n)
    assert (tab[tab[a[:, None, None], a[None, :, None]], a[None, None, :]]
            == tab[a[:, None, None], tab[a[None, :, None], a[None, None, :]]]).all()


@pytest.mark.parametrize("name", SIZES)
def test_sign_respects_multiplication(name):
    tab, _, _, sign = get_group(name)
    assert (sign[tab] == sign[:, None] ^ sign[None, :]).all()
    assert sign.sum() == (0 if name == "A5" else len(sign) // 2)


def test_product_convention_apply_left_factor_first():
    tab, _, els, _ = get_group("S3")
    idx = {p: i for i, p in enumerate(els)}
    g, h = (1, 0, 2), (0, 2, 1)
    # (g*h)(k) = h[g[k]], worked by hand
    assert els[tab[idx[g], idx[h]]] == (2, 0, 1)
    assert els[tab[idx[h], idx[g]]] == (1, 2, 0)


def test_z2_is_parity():
    tab, ident, _, sign = get_group("Z2")
    assert tab.tolist() == [[0, 1], [1, 0]] and ident == 0 and sign.tolist() == [0, 1]


@pytest.mark.parametrize("name", ["Z2", "A5"])
def test_prefix_products_match_a_plain_loop(name):
    tab, ident, _, _ = get_group(name)
    x = sample(5, 12, len(tab), np.random.default_rng(0))
    expected = np.empty_like(x)
    for b in range(5):
        cur = ident
        for t in range(12):
            cur = tab[cur, x[b, t]]
            expected[b, t] = cur
    assert (prefix_products(x, tab, ident) == expected).all()


def test_sample_shape_and_range():
    x = sample(7, 9, 60, np.random.default_rng(1))
    assert x.shape == (7, 9) and x.min() >= 0 and x.max() < 60


def test_run_prepends_bos_and_returns_real_positions():
    class Echo(torch.nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, 1)

        def forward(self, tokens, hooks=None, offset=0):
            self.seen = (tokens, offset)
            return tokens.unsqueeze(-1).float()

    model = Echo(vocab=61)
    x = sample(3, 5, 60, np.random.default_rng(2))
    out = run(model, x, offset=4)
    tokens, offset = model.seen
    assert (tokens[:, 0] == 60).all() and offset == 4
    assert out.shape == (3, 5, 1) and (out[..., 0].long().numpy() == x).all()
