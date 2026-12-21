from __future__ import annotations

from itertools import product

import pytest

from gwp.reference import compose
from gwp.reference import configurable_stride_scan
from gwp.reference import dependency_positions
from gwp.reference import hillis_steele
from gwp.reference import identity
from gwp.reference import inverse
from gwp.reference import make_group
from gwp.reference import represented_offsets
from gwp.reference import sequential_prefix
from gwp.reference import truncated_scan_counterexample


@pytest.mark.parametrize("name", ["Z2", "S3", "A5", "S5"])
def test_group_laws(name: str) -> None:
    group = make_group(name)
    e = identity(len(group[0]))
    group_set = set(group)

    assert e in group_set
    for element in group:
        assert compose(e, element) == element
        assert compose(element, e) == element
        assert inverse(element) in group_set
        assert compose(element, inverse(element)) == e

    for left in group:
        for right in group:
            assert compose(left, right) in group_set

    triples = product(group, repeat=3) if len(group) < 60 else product(group[:8], repeat=3)
    for first, second, third in triples:
        assert compose(compose(first, second), third) == compose(
            first, compose(second, third)
        )


def test_noncommutative_order_is_observable() -> None:
    group = make_group("S3")
    pair = next(
        (left, right)
        for left in group
        for right in group
        if compose(left, right) != compose(right, left)
    )
    assert sequential_prefix(pair)[-1] == compose(*pair)
    assert sequential_prefix(pair[::-1])[-1] == compose(*pair[::-1])
    assert sequential_prefix(pair)[-1] != sequential_prefix(pair[::-1])[-1]


@pytest.mark.parametrize("name,max_length", [("Z2", 8), ("S3", 5)])
def test_full_hillis_steele_matches_sequential_exhaustively(
    name: str, max_length: int
) -> None:
    group = make_group(name)
    for length in range(1, max_length + 1):
        stages = (length - 1).bit_length()
        for xs in product(group, repeat=length):
            assert hillis_steele(xs, stages) == sequential_prefix(xs)


@pytest.mark.parametrize("name", ["Z2", "S3", "A5"])
def test_truncated_scan_counterexample(name: str) -> None:
    group = make_group(name)
    xs, position = truncated_scan_counterexample(group, stages=2)
    sequential = sequential_prefix(xs)
    truncated = hillis_steele(xs, stages=2)
    assert sequential[position] != truncated[position]


def test_stride_order_matters_beyond_offset_set() -> None:
    group = make_group("S3")
    xs = next(
        list(candidate)
        for candidate in product(group, repeat=4)
        if configurable_stride_scan(candidate, [2, 1])[-1]
        != sequential_prefix(candidate)[-1]
    )
    assert set(represented_offsets([2, 1])) == {0, 1, 2, 3}
    assert represented_offsets([2, 1]) == [3, 1, 2, 0]
    assert configurable_stride_scan(xs, [2, 1])[-1] != sequential_prefix(xs)[-1]


def test_dependency_lattice() -> None:
    assert dependency_positions(layer=0, position=2, total_layers=3) == list(
        range(2, 10)
    )
    assert dependency_positions(layer=1, position=2, total_layers=3) == [2, 4, 6, 8]
    assert dependency_positions(layer=2, position=2, total_layers=3) == [2, 6]
    assert dependency_positions(layer=3, position=2, total_layers=3) == [2]


@pytest.mark.parametrize("name", ["Z2", "S3", "A5", "S5"])
def test_reference_agrees_with_training_tables(name: str) -> None:
    """gwp.reference and gwp.groups must index the same group with the same product."""
    import numpy as np

    from gwp.groups import get_group

    table, ident, elements, sign = get_group(name)
    if name == "Z2":
        elements = list(make_group("Z2"))
    assert len(elements) == len(make_group(name))
    index = {element: i for i, element in enumerate(elements)}
    for i, left in enumerate(elements):
        for j, right in enumerate(elements):
            assert table[i, j] == index[compose(left, right)]
    assert elements[ident] == identity(len(elements[0]))


def test_kary_scan_with_doubling_offsets_is_hillis_steele():
    import random
    from gwp.reference import kary_scan
    group = make_group("A5")
    rng = random.Random(0)
    for stages in range(4):
        xs = [rng.choice(group) for _ in range(12)]
        layers = [[1 << l] for l in range(stages)]
        held = kary_scan(xs, layers)
        assert [v for _, v in held] == hillis_steele(xs, stages)
        assert all(iv == (max(0, t - (1 << stages) + 1), t) for t, (iv, _) in enumerate(held))


def test_kary_scan_products_match_interval_products():
    import random
    from gwp.reference import kary_scan
    group = make_group("S5")
    rng = random.Random(1)
    xs = [rng.choice(group) for _ in range(10)]
    for layers in ([[1], [2, 4]], [[1, 2], [3]], [[1, 2], [3, 6]]):
        for (start, end), value in kary_scan(xs, layers):
            assert value == sequential_prefix(xs[start:end + 1])[-1]


def test_kary_coverage():
    from gwp.reference import kary_coverage
    assert kary_coverage([[1], [2]], 16) == 4
    assert kary_coverage([[1], [2, 4]], 16) == 6
    assert kary_coverage([[1, 2], [3]], 16) == 6
    assert kary_coverage([[1, 2], [3, 6]], 16) == 9
    assert kary_coverage([[1], [2], [4]], 6) == 6


def test_kary_scan_marks_non_adjacent_parts():
    from gwp.reference import kary_scan
    group = make_group("A5")
    held = kary_scan([group[1]] * 6, [[1], [3]])  # pairs then offset 3: gap at t >= 3
    assert held[2] is not None and held[3] is None


def test_binary_prefix_routes_for_token_pair_triple_layer():
    from gwp.reference import binary_prefix_routes, window_holdings
    held = lambda p: window_holdings(p, (1, 2, 3))
    js = {t: sorted(r[0][0] if len(r) == 2 else -1 for r in binary_prefix_routes(t, held))
          for t in range(8)}  # -1: [0, t] already held at t
    assert js[0] == [-1] and js[1] == [-1, 0] and js[2] == [-1, 0, 1]
    assert js[3] == [0, 1, 2] and js[4] == [1, 2] and js[5] == [2]
    assert js[6] == [] and js[7] == []  # coverage 6


def test_binary_prefix_routes_for_pairs_only_is_hillis_steele_coverage():
    from gwp.reference import binary_prefix_routes, window_holdings
    held = lambda p: window_holdings(p, (1, 2))
    assert [bool(binary_prefix_routes(t, held)) for t in range(6)] == [True] * 4 + [False] * 2


def test_route_values_are_prefix_products():
    import random
    from gwp.reference import binary_prefix_routes, route_value, window_holdings
    group = make_group("A5")
    rng = random.Random(2)
    xs = [rng.choice(group) for _ in range(6)]
    prefix = sequential_prefix(xs)
    value = lambda p, iv: sequential_prefix(xs[iv[0]:iv[1] + 1])[-1]
    held = lambda p: window_holdings(p, (1, 2, 3))
    for t in range(6):
        for r in binary_prefix_routes(t, held):
            assert route_value(r, value) == prefix[t]


def test_check_route_rejects_bad_routes():
    from gwp.reference import check_route
    with pytest.raises(ValueError):
        check_route(((1, (0, 1)), (3, (3, 3))), (0, 3))  # gap
    with pytest.raises(ValueError):
        check_route(((1, (0, 2)), (3, (3, 3))), (0, 3))  # part ends after its position
    with pytest.raises(ValueError):
        check_route(((2, (0, 2)),), (0, 3))  # does not cover


def test_prefix_coverage_matches_window_widths_and_probe_tables():
    from gwp.reference import held_from_suffix_probes, prefix_coverage, window_holdings
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2)), 10) == 4
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2, 3)), 10) == 6
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2, 3, 4)), 10) == 8
    probes = {0: [1.0], 1: [0.95, 1.0], 2: [0.2, 0.97, 1.0], 3: [0.1, 0.1, 0.99, 1.0], 4: [0, 0, 0.1, 0.95, 1.0]}
    assert prefix_coverage(held_from_suffix_probes(probes), 5) == 4  # pairs only: Hillis-Steele at L = 2


def test_route_coverage_with_parts_and_reads():
    from gwp.reference import binary_prefix_routes, prefix_routes, route_coverage, window_holdings
    pairs = lambda p: window_holdings(p, (1, 2))
    triples = lambda p: window_holdings(p, (1, 2, 3))
    assert route_coverage(pairs, 12) == 4
    assert route_coverage(pairs, 12, max_parts=3) == 6
    assert route_coverage(triples, 12) == 6
    assert route_coverage(triples, 12, max_parts=3) == 9
    # reads restrict routes: Hillis-Steele at L = 2 reads only t - 2 and t
    hs_reads = lambda t: {t - 2}
    assert route_coverage(pairs, 12, reads=hs_reads, max_parts=5) == 4
    # three pairs read t - 2 and t - 4
    assert route_coverage(pairs, 12, reads=lambda t: {t - 2, t - 4}, max_parts=5) == 6
    # with two parts the route sets agree with binary_prefix_routes
    for t in range(7):
        assert sorted(prefix_routes(t, triples)) == sorted(binary_prefix_routes(t, triples))
