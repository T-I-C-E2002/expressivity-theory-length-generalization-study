import itertools

import numpy as np
import torch

from gwp.exhaustive import check_shard, decode, margins, merge
from gwp.groups import get_group, prefix_products, run
from gwp.model import Transformer


def test_decode_matches_itertools_product():
    expected = np.asarray(list(itertools.product(range(5), repeat=3)))
    np.testing.assert_array_equal(decode(np.arange(125), 3, 5), expected)


def test_margins_sign_and_ties():
    logits = torch.tensor([[[2.0, 1.0, 0.5], [1.0, 1.0, 0.0]]])
    m = margins(logits, torch.tensor([[0, 0]]))
    np.testing.assert_allclose(m.numpy(), [[1.0, 0.0]])  # a tie is not a correct cell


def test_shards_agree_with_direct_evaluation():
    torch.manual_seed(0)
    table, identity, _, _ = get_group("S3")
    model = Transformer(7, 6, d=16, L=2, H=2, d_mlp=32, max_T=8).eval()
    length = 3
    shards = [check_shard(model, table, identity, length, first, chunk=7) for first in range(6)]
    result = merge(shards, length, 6)

    x = np.asarray(list(itertools.product(range(6), repeat=length)))
    with torch.no_grad():
        logits = run(model, torch.from_numpy(x))
    targets = prefix_products(x, table, identity)
    wrong = logits.argmax(-1).numpy() != targets
    assert result["sequences"] == 6 ** length
    assert result["errors_per_position"] == wrong.sum(axis=0).tolist()
    rows, cols = np.nonzero(wrong)
    got = {(int(i), int(p)) for i, p, _, _ in result["wrong"]}
    assert got == set(zip(rows.tolist(), cols.tolist()))
    direct = margins(logits, torch.from_numpy(targets)).numpy()
    np.testing.assert_allclose(result["min_margin_all"], direct.min(axis=0), rtol=1e-6)
