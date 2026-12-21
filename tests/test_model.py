import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import Transformer, apply_rope, cache_hooks, rope_cache  # noqa: E402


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


def _small(max_T):
    return Transformer(vocab=61, n_out=60, d=16, L=2, H=2, d_mlp=32, max_T=max_T).eval()


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    dh = 8
    cos, sin = rope_cache(64, dh)
    q, k = torch.randn(1, 1, 1, dh), torch.randn(1, 1, 1, dh)

    def score(m, n):
        rq = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        rk = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        return (rq * rk).sum()

    for m, n in [(3, 1), (10, 2), (20, 20)]:
        torch.testing.assert_close(score(m, n), score(m + 7, n + 7))


def test_inputs_longer_than_the_rope_cache_match_a_larger_cache():
    torch.manual_seed(0)
    short, long = _small(max_T=8), _small(max_T=256)
    long.load_state_dict(short.state_dict())
    x = torch.randint(0, 60, (2, 200))
    with torch.no_grad():
        torch.testing.assert_close(short(x), long(x), rtol=0, atol=0)


def test_outputs_ignore_later_tokens():
    torch.manual_seed(0)
    model = _small(max_T=64)
    x = torch.randint(0, 60, (2, 64))
    y = x.clone()
    y[:, 50] = (y[:, 50] + 1) % 60
    with torch.no_grad():
        ox, oy = model(x), model(y)
    torch.testing.assert_close(ox[:, :50], oy[:, :50], rtol=0, atol=0)
    assert not torch.equal(ox[:, 50:], oy[:, 50:])
