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
