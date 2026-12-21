"""S3 = Z3 ⋊ Z2 coordinates and the parity-then-signed-count (PSC) program.

Every element of S3 is uniquely r^a s^b, with r = (1, 2, 0) the 3-cycle, s a reflection,
a in Z3 and b in Z2 (b is the sign). Products are left to right, as in gwp.groups. Because
s r s = r^-1, the prefix product of x_0 .. x_t, with x_i = r^{a_i} s^{b_i}, is

    x_0 ... x_t = r^{R_t} s^{P_t},   P_t = sum_{i<=t} b_i  (mod 2),
                                     R_t = sum_{i<=t} c_i  (mod 3),
                                     c_i = (-1)^{P_{i-1}} a_i,

with P_{-1} = 0. Both sums are order-free counts once each c_i is known, so a two-layer
transformer can compute them: layer 1 finds the parity before i and signs the token's
rotation; layer 2 averages the c_i and the b_i and reads the result mod 3 and mod 2.

The rotation coordinate depends on the reference reflection. There are three, s_k = r^k s_0
for k = 0, 1, 2, giving three coordinate systems; c_i, R_t and a_i depend on k, while b_i
and P_t do not. A learned model that implements PSC must use one of them, and the
interventions in this module tell them apart (patching c_i under the wrong k predicts the
wrong output whenever the patched token's sign changes).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from gwp.groups import get_group

R_PERM = (1, 2, 0)
S0_PERM = (1, 0, 2)


@lru_cache(maxsize=None)
def coordinates(k: int = 0):
    """Return (rot, ref, elem) for reference reflection s_k = r^k s_0.

    rot[g], ref[g]: the (a, b) of element index g, with g = r^a s_k^b.
    elem[a, b]: the element index of r^a s_k^b.
    """
    tab, ident, els, sign = get_group("S3")
    idx = {p: i for i, p in enumerate(els)}
    r, s0 = idx[R_PERM], idx[S0_PERM]

    def power(g, m):
        cur = ident
        for _ in range(m % 3 if g == r else m):
            cur = tab[cur, g]
        return cur

    s = tab[power(r, k), s0]
    elem = np.zeros((3, 2), dtype=np.int64)
    rot = np.zeros(6, dtype=np.int64)
    ref = np.zeros(6, dtype=np.int64)
    for a in range(3):
        for b in range(2):
            g = tab[power(r, a), s] if b else power(r, a)
            elem[a, b] = g
            rot[g], ref[g] = a, b
    assert sorted(elem.ravel().tolist()) == list(range(6))
    assert np.array_equal(ref, sign)
    return rot, ref, elem


def psc_variables(x: np.ndarray, k: int = 0) -> dict[str, np.ndarray]:
    """All PSC variables for token sequences x [B, T] (element indices), under reference k.

    a, b    token rotation and sign
    P       inclusive prefix parity P_t;  Pex = P_{t-1} (parity before t)
    c       signed contribution (-1)^{Pex} a
    R       prefix rotation, cumsum(c) mod 3
    N       number of reflections up to t (not reduced)
    out     element r^R s^P, which equals the prefix product
    """
    rot, ref, elem = coordinates(k)
    x = np.asarray(x)
    a, b = rot[x], ref[x]
    N = np.cumsum(b, axis=1)
    P = N % 2
    Pex = (P - b) % 2
    c = np.where(Pex == 1, -a, a) % 3
    R = np.cumsum(c, axis=1) % 3
    return {"a": a, "b": b, "N": N, "P": P, "Pex": Pex, "c": c, "R": R, "out": elem[R, P]}


def psc_output(c: np.ndarray, b: np.ndarray, k: int = 0, parity_override: dict | None = None) -> np.ndarray:
    """Outputs [B, T] of the PSC program from its per-position nodes.

    c, b: the contribution and sign that each position feeds into the two layer-2 counts.
    parity_override: {t: array [B]} replaces the parity read out at position t (the variant in
    which the output's sign is read from position t's own layer-1 parity, not counted in layer 2).
    """
    _, _, elem = coordinates(k)
    R = np.cumsum(c, axis=1) % 3
    P = np.cumsum(b, axis=1) % 2
    if parity_override:
        P = P.copy()
        for t, v in parity_override.items():
            P[:, t] = v
    return elem[R, P]


# Variable kinds a spec may name. Each has a value function (what a probe or a subspace must
# carry at position `pos`) and a patch rule (how the high-level program changes when that value
# is replaced by the source's value).
KINDS = {
    "c": "signed contribution c_i (Z3); patch replaces c_i in the rotation count",
    "y": "signed token (c_i, b_i) (6 classes); patch replaces c_i and b_i in both counts",
    "b": "token sign b_i; patch replaces b_i in the parity count only",
    "pex": "parity before i; patch re-signs c_i = (-1)^{Pex} a_i with the base token's a_i",
    "parity_out": "parity read out at t (P_t); patch replaces the output's sign at t only",
    "R": "prefix rotation R_t (Z3); patch replaces the output's rotation at t only",
    "a": "token rotation a_i (Z3); patch replaces a_i and re-signs it with the base's parity, "
         "c_i = (-1)^{Pex_base} a_src (a model that copies raw tokens forward and signs them later)",
    "N": "reflection count N_i (inclusive); patch re-signs c_i = (-1)^{N_src - b_i} a_i with the base token, "
         "and with parity_at_t also sets the output's sign at t = i to N_src mod 2",
}


def variable_value(kind: str, v: dict, pos: int) -> np.ndarray:
    """Class label [B] of a variable kind at position pos, from psc_variables output v."""
    if kind == "c":
        return v["c"][:, pos]
    if kind == "y":
        return v["c"][:, pos] * 2 + v["b"][:, pos]
    if kind == "b":
        return v["b"][:, pos]
    if kind == "pex":
        return v["Pex"][:, pos]
    if kind in ("parity_out", "P"):
        return v["P"][:, pos]
    if kind == "R":
        return v["R"][:, pos]
    if kind == "N":
        return v["N"][:, pos]
    if kind == "a":
        return v["a"][:, pos]
    raise ValueError(kind)


N_CLASSES = {"c": 3, "y": 6, "b": 2, "pex": 2, "parity_out": 2, "P": 2, "R": 3, "a": 3}


def expected_after_patches(x_base: np.ndarray, patches: list[tuple[str, int, np.ndarray]], k: int = 0,
                           parity_at_t: bool = False) -> np.ndarray:
    """Program outputs [B, T] for the base sequences after replacing variables by their source values.

    patches: (kind, pos, x_source) triples. parity_at_t: the variant in which the output sign at
    each t is position t's own parity (then 'b' patches at i < t do not reach outputs at t > i,
    and 'parity_out' overrides it); otherwise the sign is the layer-2 count of b.
    """
    vb = psc_variables(x_base, k)
    c, b = vb["c"].copy(), vb["b"].copy()
    override, rot_override = {}, {}
    for kind, pos, xs in patches:
        vs = psc_variables(xs, k)
        if kind == "c":
            c[:, pos] = vs["c"][:, pos]
        elif kind == "y":
            c[:, pos], b[:, pos] = vs["c"][:, pos], vs["b"][:, pos]
        elif kind == "b":
            b[:, pos] = vs["b"][:, pos]
        elif kind == "pex":
            c[:, pos] = np.where(vs["Pex"][:, pos] == 1, -vb["a"][:, pos], vb["a"][:, pos]) % 3
        elif kind == "parity_out":
            override[pos] = vs["P"][:, pos]
        elif kind == "R":
            rot_override[pos] = vs["R"][:, pos]
        elif kind == "a":
            c[:, pos] = np.where(vb["Pex"][:, pos] == 1, -vs["a"][:, pos], vs["a"][:, pos]) % 3
        elif kind == "N":
            pex = (vs["N"][:, pos] - vb["b"][:, pos]) % 2
            c[:, pos] = np.where(pex == 1, -vb["a"][:, pos], vb["a"][:, pos]) % 3
            if parity_at_t:
                override[pos] = vs["N"][:, pos] % 2
        else:
            raise ValueError(kind)
    if parity_at_t:
        # The sign at t is fixed by position t's own (unpatched) parity unless overridden there.
        P = vb["P"].copy()
        for t, val in override.items():
            P[:, t] = val
        R = np.cumsum(c, axis=1) % 3
    else:
        R = np.cumsum(c, axis=1) % 3
        P = np.cumsum(b, axis=1) % 2
        for t, val in override.items():
            P[:, t] = val
    for t, val in rot_override.items():
        R[:, t] = val
    _, _, elem = coordinates(k)
    return elem[R, P]


def value_preserving_source(x: np.ndarray, kind: str, pos: int, k: int, rng, max_tries: int = 200) -> np.ndarray:
    """Sources that differ from x but give the same value of `kind` at `pos` (for specificity).

    Every token at or before pos is resampled; rows are redrawn until the variable's value
    matches the base's. Rows that never match keep the base sequence (and are counted as such
    by the caller through equality with x).
    """
    B, T = x.shape
    target = variable_value(kind, psc_variables(x, k), pos)
    out = x.copy()
    todo = np.ones(B, dtype=bool)
    for _ in range(max_tries):
        if not todo.any():
            break
        cand = x.copy()
        cand[todo, : pos + 1] = rng.integers(0, 6, size=(int(todo.sum()), pos + 1))
        ok = todo & (variable_value(kind, psc_variables(cand, k), pos) == target) & (cand != x).any(1)
        out[ok] = cand[ok]
        todo &= ~ok
    return out


def class_shuffle(x: np.ndarray, rng) -> np.ndarray:
    """Permute tokens among positions with equal (b_i, Pex_i), per row. Keeps every P_t, every
    Pex_i and the multiset of c^k for every k, so the final product is unchanged."""
    v = psc_variables(x, 0)
    key = v["b"] * 2 + v["Pex"]
    xs = x.copy()
    for r in range(len(x)):
        for c in range(4):
            pos = np.flatnonzero(key[r] == c)
            if len(pos) > 1:
                xs[r, pos] = x[r, rng.permutation(pos)]
    return xs


def k_shuffle(x: np.ndarray, k: int, rng) -> np.ndarray:
    """Permute the contributions c^k across positions, keeping every b_i (so every Pex_i and P_t)
    and rebuilding each token as r^{(-1)^{Pex_i} c} s_k^{b_i}. The final product is unchanged; the
    multiset of c^{k'} for k' != k changes whenever reflection tokens move."""
    _, _, elem = coordinates(k)
    v = psc_variables(x, k)
    c = np.take_along_axis(v["c"], np.argsort(rng.random(x.shape), axis=1), axis=1)
    a = np.where(v["Pex"] == 1, -c, c) % 3
    return elem[a, v["b"]]
