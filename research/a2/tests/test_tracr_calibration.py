from __future__ import annotations

import numpy as np
import pytest
from tracr.compiler import compiling

from a2calibration.tracr_calibration import build_programs
from a2calibration.tracr_calibration import decode_residual
from a2calibration.tracr_calibration import find_label_dimensions
from a2calibration.tracr_calibration import forward_from_embeddings


@pytest.mark.parametrize("name", ["mirror_equal", "prefix_one_fraction"])
def test_manual_forward_matches_tracr(name: str) -> None:
    spec = build_programs()[name]
    model = compiling.compile_rasp_to_model(
        spec.program,
        vocab={0, 1},
        max_seq_len=4,
        causal=spec.causal,
        compiler_bos="BOS",
        compiler_pad="PAD",
        mlp_exactness=100,
    )
    tokens = ["BOS", 1, 0, 1, 1]
    output = model.apply(tokens)
    assert all(
        np.isfinite(np.asarray(array)).all()
        for module in model.params.values()
        for array in module.values()
    )
    final, residuals = forward_from_embeddings(
        np.asarray(output.input_embeddings), model.params, model.model_config
    )

    assert len(residuals) == len(output.residuals)
    for manual, compiled in zip(residuals, output.residuals):
        np.testing.assert_allclose(manual, compiled, atol=1e-5, rtol=1e-5)

    dimensions = find_label_dimensions(model.residual_labels, spec.output_variable)
    decoded = decode_residual(
        final, model.residual_labels, dimensions, spec.output_kind
    )
    if spec.output_kind == "categorical":
        assert decoded == output.decoded[1:]
    else:
        np.testing.assert_allclose(decoded, output.decoded[1:], atol=1e-5, rtol=1e-5)
