import numpy as np

from gwp.evaluate import _batches


def test_batches_stream_complete_domain():
    domain = ((left, right) for left in range(2) for right in range(3))
    batches = list(_batches(domain, batch_size=4))
    assert [batch.shape for batch in batches] == [(4, 2), (2, 2)]
    np.testing.assert_array_equal(
        np.concatenate(batches),
        np.asarray([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]),
    )
