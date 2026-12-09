import sys
from pathlib import Path

import torch


MODEL_CODE = Path(__file__).resolve().parents[3] / "expressivity-theory"
sys.path.insert(0, str(MODEL_CODE))

from model import Transformer, cache_hooks  # noqa: E402


HOOKS = [
    "resid_pre0",
    "attn_in0",
    "attn_q0",
    "attn_k0",
    "attn_v0",
    "attn_pat0",
    "attn_z0",
    "head_out0",
    "attn_out0",
    "resid_mid0",
    "mlp_in0",
    "mlp_pre0",
    "mlp_post0",
    "mlp_out0",
    "resid_post0",
    "resid_final",
]


def _model():
    torch.manual_seed(0)
    return Transformer(
        vocab=7,
        n_out=6,
        d=8,
        L=1,
        H=2,
        d_mlp=12,
        max_T=8,
        pos="rope",
    ).eval()


def test_hook_boundaries_reconstruct_block_computation():
    model = _model()
    tokens = torch.tensor([[6, 1, 2, 3]])
    hooks, cache = cache_hooks(HOOKS)
    with torch.no_grad():
        hooked_output = model(tokens, hooks)
        clean_output = model(tokens)

    torch.testing.assert_close(hooked_output, clean_output, rtol=0, atol=0)
    assert cache["resid_pre0"].shape == (1, 4, 8)
    assert cache["attn_q0"].shape == (1, 2, 4, 4)
    assert cache["attn_pat0"].shape == (1, 2, 4, 4)
    assert cache["head_out0"].shape == (1, 2, 4, 8)
    assert cache["mlp_pre0"].shape == (1, 4, 12)

    torch.testing.assert_close(
        cache["attn_z0"], cache["attn_pat0"] @ cache["attn_v0"]
    )
    torch.testing.assert_close(
        cache["attn_out0"], cache["head_out0"].sum(dim=1)
    )
    torch.testing.assert_close(
        cache["resid_mid0"], cache["resid_pre0"] + cache["attn_out0"]
    )
    torch.testing.assert_close(
        cache["mlp_post0"], torch.relu(cache["mlp_pre0"])
    )
    torch.testing.assert_close(
        cache["resid_post0"], cache["resid_mid0"] + cache["mlp_out0"]
    )
    torch.testing.assert_close(cache["resid_final"], cache["resid_post0"])

    upper_triangle = torch.triu(cache["attn_pat0"], diagonal=1)
    torch.testing.assert_close(upper_triangle, torch.zeros_like(upper_triangle))
    torch.testing.assert_close(
        cache["attn_pat0"].sum(dim=-1),
        torch.ones_like(cache["attn_pat0"].sum(dim=-1)),
    )


def test_value_patch_changes_content_without_changing_routing():
    model = _model()
    tokens = torch.tensor([[6, 1, 2, 3]])
    clean_hooks, clean = cache_hooks(["attn_pat0", "attn_z0", "resid_final"])
    with torch.no_grad():
        model(tokens, clean_hooks)

    patched_store = {}

    def zero_values(values):
        patched_store["attn_v0"] = values.detach()
        return torch.zeros_like(values)

    patched_hooks, patched = cache_hooks(["attn_pat0", "attn_z0", "resid_final"])
    patched_hooks["attn_v0"] = zero_values
    with torch.no_grad():
        model(tokens, patched_hooks)

    torch.testing.assert_close(
        patched["attn_pat0"], clean["attn_pat0"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        patched["attn_z0"], torch.zeros_like(patched["attn_z0"])
    )
    assert not torch.equal(patched["resid_final"], clean["resid_final"])


def test_attention_pattern_patch_changes_routing_with_fixed_values():
    model = _model()
    tokens = torch.tensor([[6, 1, 2, 3]])
    clean_hooks, clean = cache_hooks(["attn_v0", "attn_pat0", "attn_z0"])
    with torch.no_grad():
        model(tokens, clean_hooks)

    def attend_to_self(pattern):
        replacement = torch.zeros_like(pattern)
        diagonal = torch.arange(pattern.shape[-1])
        replacement[:, :, diagonal, diagonal] = 1
        patched["attn_pat0"] = replacement.detach()
        return replacement

    patched_hooks, patched = cache_hooks(["attn_v0", "attn_pat0", "attn_z0"])
    patched_hooks["attn_pat0"] = attend_to_self
    with torch.no_grad():
        model(tokens, patched_hooks)

    torch.testing.assert_close(patched["attn_v0"], clean["attn_v0"], rtol=0, atol=0)
    assert not torch.equal(patched["attn_pat0"], clean["attn_pat0"])
    assert not torch.equal(patched["attn_z0"], clean["attn_z0"])


def test_model_rejects_invalid_attention_geometry():
    try:
        Transformer(vocab=7, n_out=6, d=10, H=3)
    except ValueError as error:
        assert str(error) == "d must be divisible by H"
    else:
        raise AssertionError("invalid head geometry was accepted")

    try:
        Transformer(vocab=7, n_out=6, d=12, H=4, pos="rope")
    except ValueError as error:
        assert str(error) == "RoPE requires an even head dimension"
    else:
        raise AssertionError("odd RoPE head dimension was accepted")
