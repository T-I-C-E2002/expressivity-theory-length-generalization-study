"""Dependency-light finite-group prefix reference implementations.

Elements are permutation tuples, composed with the same apply-left-then-right rule as
gwp.groups. These references are what extracted programs and predictions are checked against.
"""

from __future__ import annotations

from itertools import permutations
from typing import Iterable, Sequence, TypeVar


Element = tuple[int, ...]
T = TypeVar("T")


def compose(left: Element, right: Element) -> Element:
    """Compose permutations using the repository's apply-left-then-right rule."""
    if len(left) != len(right):
        raise ValueError("permutations must have equal degree")
    return tuple(right[left[i]] for i in range(len(left)))


def identity(degree: int) -> Element:
    if degree < 1:
        raise ValueError("degree must be positive")
    return tuple(range(degree))


def inverse(element: Element) -> Element:
    out = [0] * len(element)
    for i, image in enumerate(element):
        out[image] = i
    return tuple(out)


def permutation_parity(element: Element) -> int:
    inversions = sum(
        element[i] > element[j]
        for i in range(len(element))
        for j in range(i + 1, len(element))
    )
    return inversions % 2


def make_group(name: str) -> tuple[Element, ...]:
    if name == "Z2":
        return ((0, 1), (1, 0))
    if name == "S3":
        return tuple(permutations(range(3)))
    if name == "A5":
        return tuple(p for p in permutations(range(5)) if permutation_parity(p) == 0)
    if name == "S5":
        return tuple(permutations(range(5)))
    raise ValueError(f"unknown group: {name}")


def sequential_prefix(xs: Sequence[Element]) -> list[Element]:
    if not xs:
        return []
    state = identity(len(xs[0]))
    out = []
    for element in xs:
        state = compose(state, element)
        out.append(state)
    return out


def hillis_steele(xs: Sequence[Element], stages: int | None = None) -> list[Element]:
    """Run an ordered inclusive Hillis-Steele scan for a fixed stage count."""
    if stages is None:
        stages = (len(xs) - 1).bit_length()
    if stages < 0:
        raise ValueError("stages must be nonnegative")

    state = list(xs)
    for layer in range(stages):
        stride = 1 << layer
        previous = state.copy()
        for position in range(stride, len(state)):
            state[position] = compose(previous[position - stride], previous[position])
    return state


def configurable_stride_scan(
    xs: Sequence[Element], strides: Iterable[int]
) -> list[Element]:
    state = list(xs)
    for stride in strides:
        if stride <= 0:
            raise ValueError("strides must be positive")
        previous = state.copy()
        for position in range(stride, len(state)):
            state[position] = compose(previous[position - stride], previous[position])
    return state


def represented_offsets(strides: Iterable[int]) -> list[int]:
    """Return ordered backward offsets represented by a homogeneous schedule."""
    offsets = [0]
    for stride in strides:
        if stride <= 0:
            raise ValueError("strides must be positive")
        offsets = [stride + offset for offset in offsets] + offsets
    return offsets


def dependency_positions(layer: int, position: int, total_layers: int) -> list[int]:
    """Final positions structurally reachable from a Hillis-Steele state."""
    if not 0 <= layer <= total_layers:
        raise ValueError("layer must be between zero and total_layers")
    stride = 1 << layer
    count = 1 << (total_layers - layer)
    return [position + q * stride for q in range(count)]


def truncated_scan_counterexample(
    group: Sequence[Element], stages: int
) -> tuple[list[Element], int]:
    """Construct an input separating a truncated scan from a full prefix."""
    if stages < 0:
        raise ValueError("stages must be nonnegative")
    if len(group) < 2:
        raise ValueError("group must contain a nonidentity element")
    degree = len(group[0])
    e = identity(degree)
    nonidentity = next(element for element in group if element != e)
    coverage = 1 << stages
    xs = [nonidentity] + [e] * coverage
    return xs, coverage
