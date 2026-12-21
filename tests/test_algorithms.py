import random
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from algorithms import (  # noqa: E402
    binary_prefix_routes,
    check_route,
    configurable_stride_scan,
    dependency_positions,
    held_from_suffix_probes,
    hillis_steele,
    kary_coverage,
    kary_scan,
    prefix_coverage,
    prefix_routes,
    represented_offsets,
    route_coverage,
    route_value,
    truncated_scan_counterexample,
    window_holdings,
)
from groups import get_group, prefix_products  # noqa: E402


def _group(name):
    tab, ident, _, _ = get_group(name)
    return tab, ident


def _prefix(xs, tab, ident):
    """True prefix products of one sequence, from the training-target code."""
    return prefix_products(np.asarray([xs]), tab, ident)[0].tolist()


def _product(xs, tab, ident):
    return _prefix(xs, tab, ident)[-1]


# Hillis-Steele and stride scans (from bartu-experiment research/a2/tests/test_group_prefix.py)


@pytest.mark.parametrize("name,max_length", [("Z2", 8), ("S3", 5)])
def test_full_hillis_steele_matches_prefix_products_exhaustively(name, max_length):
    tab, ident = _group(name)
    for length in range(1, max_length + 1):
        stages = (length - 1).bit_length()
        xs = np.array(list(product(range(len(tab)), repeat=length)))
        expected = prefix_products(xs, tab, ident).tolist()
        assert [hillis_steele(row, tab, stages) for row in xs] == expected


@pytest.mark.parametrize("name", ["Z2", "S3", "A5"])
def test_truncated_scan_counterexample(name):
    tab, ident = _group(name)
    xs, position = truncated_scan_counterexample(tab, ident, stages=2)
    assert _prefix(xs, tab, ident)[position] != hillis_steele(xs, tab, stages=2)[position]


def test_stride_order_matters_beyond_offset_set():
    tab, ident = _group("S3")
    xs = next(
        list(candidate)
        for candidate in product(range(6), repeat=4)
        if configurable_stride_scan(candidate, [2, 1], tab)[-1] != _product(candidate, tab, ident)
    )
    assert set(represented_offsets([2, 1])) == {0, 1, 2, 3}
    assert represented_offsets([2, 1]) == [3, 1, 2, 0]
    assert configurable_stride_scan(xs, [2, 1], tab)[-1] != _product(xs, tab, ident)


def test_dependency_lattice():
    assert dependency_positions(layer=0, position=2, total_layers=3) == list(range(2, 10))
    assert dependency_positions(layer=1, position=2, total_layers=3) == [2, 4, 6, 8]
    assert dependency_positions(layer=2, position=2, total_layers=3) == [2, 6]
    assert dependency_positions(layer=3, position=2, total_layers=3) == [2]


# Interval programs (written on q2-q3)


def test_kary_scan_with_doubling_offsets_is_hillis_steele():
    tab, _ = _group("A5")
    rng = random.Random(0)
    for stages in range(4):
        xs = [rng.randrange(60) for _ in range(12)]
        layers = [[1 << l] for l in range(stages)]
        held = kary_scan(xs, layers, tab)
        assert [v for _, v in held] == hillis_steele(xs, tab, stages)
        assert all(iv == (max(0, t - (1 << stages) + 1), t) for t, (iv, _) in enumerate(held))


def test_kary_scan_products_match_interval_products():
    tab, ident = _group("S5")
    rng = random.Random(1)
    xs = [rng.randrange(120) for _ in range(10)]
    for layers in ([[1], [2, 4]], [[1, 2], [3]], [[1, 2], [3, 6]]):
        for (start, end), value in kary_scan(xs, layers, tab):
            assert value == _product(xs[start:end + 1], tab, ident)


def test_kary_scan_without_a_table_gives_intervals_only():
    tab, _ = _group("A5")
    with_values = kary_scan([3] * 8, [[1, 2], [3]], tab)
    intervals_only = kary_scan([3] * 8, [[1, 2], [3]])
    assert [h and h[0] for h in with_values] == [h and h[0] for h in intervals_only]
    assert all(h is None or h[1] is None for h in intervals_only)


def test_kary_coverage():
    assert kary_coverage([[1], [2]], 16) == 4
    assert kary_coverage([[1], [2, 4]], 16) == 6
    assert kary_coverage([[1, 2], [3]], 16) == 6
    assert kary_coverage([[1, 2], [3, 6]], 16) == 9
    assert kary_coverage([[1], [2], [4]], 6) == 6


def test_kary_scan_marks_non_adjacent_parts():
    tab, _ = _group("A5")
    held = kary_scan([1] * 6, [[1], [3]], tab)  # pairs then offset 3: gap at t >= 3
    assert held[2] is not None and held[3] is None


def test_binary_prefix_routes_for_token_pair_triple_layer():
    held = lambda p: window_holdings(p, (1, 2, 3))
    js = {t: sorted(r[0][0] if len(r) == 2 else -1 for r in binary_prefix_routes(t, held))
          for t in range(8)}  # -1: [0, t] already held at t
    assert js[0] == [-1] and js[1] == [-1, 0] and js[2] == [-1, 0, 1]
    assert js[3] == [0, 1, 2] and js[4] == [1, 2] and js[5] == [2]
    assert js[6] == [] and js[7] == []  # coverage 6


def test_binary_prefix_routes_for_pairs_only_is_hillis_steele_coverage():
    held = lambda p: window_holdings(p, (1, 2))
    assert [bool(binary_prefix_routes(t, held)) for t in range(6)] == [True] * 4 + [False] * 2


def test_route_values_are_prefix_products():
    tab, ident = _group("A5")
    rng = random.Random(2)
    xs = [rng.randrange(60) for _ in range(6)]
    prefix = _prefix(xs, tab, ident)
    value = lambda p, iv: _product(xs[iv[0]:iv[1] + 1], tab, ident)
    held = lambda p: window_holdings(p, (1, 2, 3))
    for t in range(6):
        for r in binary_prefix_routes(t, held):
            assert route_value(r, value, tab) == prefix[t]


def test_check_route_rejects_bad_routes():
    with pytest.raises(ValueError):
        check_route(((1, (0, 1)), (3, (3, 3))), (0, 3))  # gap
    with pytest.raises(ValueError):
        check_route(((1, (0, 2)), (3, (3, 3))), (0, 3))  # part ends after its position
    with pytest.raises(ValueError):
        check_route(((2, (0, 2)),), (0, 3))  # does not cover


def test_prefix_coverage_matches_window_widths_and_probe_tables():
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2)), 10) == 4
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2, 3)), 10) == 6
    assert prefix_coverage(lambda p: window_holdings(p, (1, 2, 3, 4)), 10) == 8
    probes = {0: [1.0], 1: [0.95, 1.0], 2: [0.2, 0.97, 1.0], 3: [0.1, 0.1, 0.99, 1.0],
              4: [0, 0, 0.1, 0.95, 1.0]}
    assert prefix_coverage(held_from_suffix_probes(probes), 5) == 4  # pairs only: HS at L = 2


def test_route_coverage_with_parts_and_reads():
    pairs = lambda p: window_holdings(p, (1, 2))
    triples = lambda p: window_holdings(p, (1, 2, 3))
    assert route_coverage(pairs, 12) == 4
    assert route_coverage(pairs, 12, max_parts=3) == 6
    assert route_coverage(triples, 12) == 6
    assert route_coverage(triples, 12, max_parts=3) == 9
    # reads restrict routes: Hillis-Steele at L = 2 reads only t - 2 and t
    assert route_coverage(pairs, 12, reads=lambda t: {t - 2}, max_parts=5) == 4
    # three pairs read t - 2 and t - 4
    assert route_coverage(pairs, 12, reads=lambda t: {t - 2, t - 4}, max_parts=5) == 6
    # with two parts the route sets agree with binary_prefix_routes
    for t in range(7):
        assert sorted(prefix_routes(t, triples)) == sorted(binary_prefix_routes(t, triples))
