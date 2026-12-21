"""Compile a known group-prefix program with Tracr and run it as a gwp-style torch model.

The torch module reproduces Tracr's no-LayerNorm forward pass (as in Bartu's
a2calibration.tracr_calibration.forward_from_embeddings) and exposes gwp hook names
(resid_pre{l}, resid_post{l}), so every gwp.analysis tool runs on it unchanged. Token ids
0..n-1 are group elements in gwp.groups order; id n is BOS, as gwp.groups.run expects.

Program (Hillis-Steele, L = 2, binary): layer 1 builds pair(t) = x_{t-1} * x_t; layer 2 builds
out(t) = pair(t-2) * pair(t). At t = 3 the output is the full prefix, with pair(1) = [0,1] and
pair(3) = [2,3] in the layer-1 output, in compiler-labelled dimensions (ground truth).
A second program, compile_psc, is the S3 parity-then-signed-count program of gwp.s3: the
parity of the prefix is a mean of the sign bit, the signed contribution c_i is a lookup on
(parity before i, token), and the rotation is a mean of c_i / 2, read mod 3. Tracr's value-set
inference only allows the means 1/n (its TODO b/255936408); _exact_mean_value_sets replaces
it while compiling so that every mean k/n of the averaged values is representable.

Requires the `tracr` conda environment (jax, haiku, tracr); not imported by gwp otherwise.
"""
from __future__ import annotations

import ast
import math

import numpy as np
import torch
import torch.nn as nn

from gwp.groups import get_group


def compile_hillis_steele(group: str, max_seq_len: int = 4):
    from tracr.compiler import compiling
    from tracr.rasp import rasp

    tab, ident, _, _ = get_group(group)
    n = len(tab)
    compose = lambda a, b: int(tab[a, b]) if a is not None and b is not None else ident
    prev = rasp.Aggregate(rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == q - 1),
                          rasp.tokens).named("prev")
    pair = rasp.SequenceMap(compose, prev, rasp.tokens).named("pair")
    prev2 = rasp.Aggregate(rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == q - 2),
                           pair).named("prev2")
    out = rasp.SequenceMap(compose, prev2, pair).named("out")
    model = compiling.compile_rasp_to_model(out, vocab=set(range(n)), max_seq_len=max_seq_len,
                                            compiler_bos="BOS", causal=True)
    return model


class _exact_mean_value_sets:
    """Context manager: Tracr basis inference with every mean of averaged values, not only 1/n."""

    def __enter__(self):
        import itertools
        import networkx as nx
        from tracr.compiler import basis_inference, nodes
        from tracr.craft import bases
        from tracr.rasp import rasp

        self.module, self.orig = basis_inference, basis_inference.infer_bases
        orig = self.orig

        def means(values, max_seq_len):
            out, sums = set(), {0.0}
            for n in range(1, max_seq_len + 1):
                sums = {s + v for s in sums for v in values}
                out |= {s / n for s in sums}
            return out

        def infer_bases(graph, sink, vocab, max_seq_len):
            orig(graph, sink, vocab, max_seq_len)
            for nid in nx.topological_sort(graph):
                expr = graph.nodes[nid].get(nodes.EXPR)
                if not isinstance(expr, rasp.SOp):
                    continue
                vs = None
                if isinstance(expr, rasp.Aggregate) and rasp.is_numerical(expr):
                    vs = means(graph.nodes[expr.sop.label][nodes.VALUE_SET], max_seq_len)
                elif isinstance(expr, rasp.Map):
                    vs = {expr.f(v) for v in graph.nodes[expr.inner.label][nodes.VALUE_SET]}
                elif isinstance(expr, rasp.SequenceMap):
                    vs = {expr.f(a, b) for a, b in itertools.product(
                        graph.nodes[expr.fst.label][nodes.VALUE_SET], graph.nodes[expr.snd.label][nodes.VALUE_SET])}
                if vs is None:
                    continue
                graph.nodes[nid][nodes.VALUE_SET] = vs
                if rasp.is_categorical(expr):
                    graph.nodes[nid][nodes.OUTPUT_BASIS] = bases.VectorSpaceWithBasis.from_values(expr.label, vs).basis

        basis_inference.infer_bases = infer_bases
        return self

    def __exit__(self, *exc):
        self.module.infer_bases = self.orig
        return False


def compile_psc(k: int = 0, max_seq_len: int = 6, mlp_exactness: int = 10000):
    """Tracr model of the S3 parity-then-signed-count program under reference reflection k.

    Variables (residual names): b (token sign), P (inclusive prefix parity), Pex (parity before
    t), c (signed contribution), R (prefix rotation), out (the prefix product, = elem[R, P]).
    The output's sign is read from position t's own P (the parity_at_t variant of gwp.s3)."""
    from math import lcm

    from tracr.compiler import compiling
    from tracr.rasp import rasp

    from gwp.s3 import coordinates

    rot, ref, elem = coordinates(k)
    D = lcm(*range(1, max_seq_len + 1))
    tok, idx = rasp.tokens, rasp.indices
    prevs = rasp.Select(idx, idx, rasp.Comparison.LEQ).named("prevs")
    bnum = rasp.numerical(rasp.Map(lambda t: float(ref[t]), tok)).named("bnum")
    fracb = rasp.numerical(rasp.Aggregate(prevs, bnum, default=0)).named("fracb")
    fcat = rasp.categorical(rasp.Map(lambda f: round(f * D), fracb)).named("fcat")
    P = rasp.categorical(rasp.SequenceMap(lambda f, i: round(f * (i + 1) / D) % 2, fcat, idx)).named("P")
    Pex = rasp.categorical(rasp.SequenceMap(lambda p, t: (p - int(ref[t])) % 2, P, tok)).named("Pex")
    c = rasp.categorical(rasp.SequenceMap(lambda p, t: (-int(rot[t]) if p else int(rot[t])) % 3, Pex, tok)).named("c")
    cnum = rasp.numerical(rasp.Map(lambda v: v / 2, c)).named("cnum")
    fracc = rasp.numerical(rasp.Aggregate(prevs, cnum, default=0)).named("fracc")
    ccat = rasp.categorical(rasp.Map(lambda f: round(f * 2 * D), fracc)).named("ccat")
    R = rasp.categorical(rasp.SequenceMap(lambda f, i: round(f * (i + 1) / D) % 3, ccat, idx)).named("R")
    out = rasp.categorical(rasp.SequenceMap(lambda r, p: int(elem[r, p]), R, P)).named("out")
    with _exact_mean_value_sets():
        return compiling.compile_rasp_to_model(out, vocab=set(range(6)), max_seq_len=max_seq_len,
                                               compiler_bos="BOS", causal=True, mlp_exactness=mlp_exactness)


def export(assembled) -> dict:
    """Plain-data copy of an assembled Tracr model (picklable; no jax objects)."""
    c = assembled.model_config
    return {"params": {k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in assembled.params.items()},
            "num_layers": c.num_layers, "num_heads": c.num_heads, "key_size": c.key_size,
            "encoding_map": dict(assembled.input_encoder.encoding_map),
            "residual_labels": [str(b) for b in assembled.residual_labels]}


class TracrTorch(nn.Module):
    """Torch forward for an assembled Tracr model, with gwp hooks and gwp token ids."""

    def __init__(self, assembled, group: str):
        super().__init__()
        data = assembled if isinstance(assembled, dict) else export(assembled)
        tab, _, _, _ = get_group(group)
        self.n = len(tab)
        self.p = {k: {kk: torch.tensor(vv, dtype=torch.float32) for kk, vv in v.items()}
                  for k, v in data["params"].items()}
        self.num_layers, self.num_heads, self.key_size = data["num_layers"], data["num_heads"], data["key_size"]
        enc = data["encoding_map"]
        self.tok_index = torch.tensor([enc[i] for i in range(self.n)] + [enc["BOS"]])
        self.emb = nn.Embedding(self.n + 1, 1)  # only num_embeddings is used, by gwp.groups.run
        self.labels = labels = list(data["residual_labels"])
        out_dims = self.dims("out")
        values = [ast.literal_eval(labels[i].split(":", 1)[1]) for i in out_dims]
        order = sorted(range(len(values)), key=lambda k: values[k])
        assert [values[k] for k in order] == list(range(self.n))
        self.out_dims = [out_dims[k] for k in order]
        self.blocks = [None] * self.num_layers  # gwp code reads len(model.blocks)

    def dims(self, name):
        """Residual dimensions of a RASP variable (labels look like '<name>_<id>:<value>')."""
        stem = lambda l: l.split(":", 1)[0]
        return [i for i, l in enumerate(self.labels) if stem(l) == name or stem(l).rsplit("_", 1)[0] == name]

    def forward(self, idx, hooks=None, offset=0):
        def hk(name, t):
            if hooks and name in hooks:
                r = hooks[name](t)
                return t if r is None else r
            return t

        B, T = idx.shape
        toks = self.tok_index[idx]
        x = self.p["token_embed"]["embeddings"][toks] + self.p["pos_embed"]["embeddings"][torch.arange(T)]
        H, k = self.num_heads, self.key_size
        lin = lambda z, q: z @ q["w"] + (q["b"] if "b" in q else 0)
        for l in range(self.num_layers):
            x = hk(f"resid_pre{l}", x)
            a = f"transformer/layer_{l}/attn"
            q = lin(x, self.p[f"{a}/query"]).view(B, T, H, k)
            kk = lin(x, self.p[f"{a}/key"]).view(B, T, H, k)
            v = lin(x, self.p[f"{a}/value"]).view(B, T, H, -1)
            s = torch.einsum("bthd,bThd->bhtT", q, kk) / math.sqrt(k)
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), -1e30)
            z = torch.einsum("bhtT,bThd->bthd", s.softmax(-1), v).reshape(B, T, -1)
            x = x + lin(z, self.p[f"{a}/linear"])
            m = f"transformer/layer_{l}/mlp"
            x = x + lin(torch.relu(lin(x, self.p[f"{m}/linear_1"])), self.p[f"{m}/linear_2"])
            x = hk(f"resid_post{l}", x)
        x = hk("resid_final", x)
        return x[..., self.out_dims]
