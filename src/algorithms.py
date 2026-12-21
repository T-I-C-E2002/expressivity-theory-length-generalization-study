"""Hypothesized algorithms for the prefix-product task, and tools to compare them with models.

Elements are indices into a group table from groups.get_group, and the product of a and b is
tab[a, b] (apply a first, then b). Interval [i, j] is the product x_i x_{i+1} ... x_j.

- Hillis-Steele and stride scans: the parallel-scan construction behind the 2^L depth
  prediction, the offsets and dependencies it implies, and inputs that separate a truncated
  scan from the true prefix.
- Interval programs: homogeneous k-ary scans (kary_scan) and position-dependent programs
  described by the intervals each position holds; routes are the ways a prefix [0, t] can be
  assembled from held intervals, and coverage is how many leading positions a program gets.
"""

from __future__ import annotations

from typing import Iterable, Sequence

Interval = tuple[int, int]


# Hillis-Steele and stride scans


def hillis_steele(xs: Sequence[int], tab, stages: int | None = None) -> list[int]:
    """Run an ordered inclusive Hillis-Steele scan for a fixed stage count."""
    if stages is None:
        stages = (len(xs) - 1).bit_length()
    if stages < 0:
        raise ValueError("stages must be nonnegative")
    return configurable_stride_scan(xs, [1 << layer for layer in range(stages)], tab)


def configurable_stride_scan(xs: Sequence[int], strides: Iterable[int], tab) -> list[int]:
    """At each stage, position p takes state[p - stride] * state[p] (when p >= stride)."""
    state = [int(x) for x in xs]
    for stride in strides:
        if stride <= 0:
            raise ValueError("strides must be positive")
        previous = state.copy()
        for position in range(stride, len(state)):
            state[position] = int(tab[previous[position - stride], previous[position]])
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


def truncated_scan_counterexample(tab, ident: int, stages: int) -> tuple[list[int], int]:
    """Construct an input separating a truncated scan from a full prefix.

    Returns (xs, position): a scan with `stages` stages is wrong at `position` on xs."""
    if stages < 0:
        raise ValueError("stages must be nonnegative")
    if len(tab) < 2:
        raise ValueError("group must contain a nonidentity element")
    nonidentity = next(g for g in range(len(tab)) if g != ident)
    coverage = 1 << stages
    return [nonidentity] + [ident] * coverage, coverage


# Interval programs


def kary_scan(
    xs: Sequence[int], layers: Sequence[Iterable[int]], tab=None
) -> list[tuple[Interval, int | None] | None]:
    """Run a homogeneous k-ary interval program and return, per position, (interval, product).

    `layers[l]` is the set of positive backward offsets that layer l reads besides the position
    itself. At position t, the new state is the ordered product of the states held at t - o for
    every offset o with t - o >= 0 (oldest first), then the state at t. Layer offsets {1}, {2},
    {4}, ... reproduce Hillis-Steele. A position whose parts are not adjacent intervals (a gap
    or an overlap) holds no interval product and becomes None, as does anything built from it.
    Without `tab` only the intervals are computed and every product is None.
    """
    state: list[tuple[Interval, int | None] | None] = [
        ((t, t), None if tab is None else int(x)) for t, x in enumerate(xs)
    ]
    for offsets in layers:
        offsets = sorted(set(offsets), reverse=True)
        if any(o <= 0 for o in offsets):
            raise ValueError("offsets must be positive")
        previous = state.copy()
        for t in range(len(xs)):
            parts = [previous[t - o] for o in offsets if t - o >= 0] + [previous[t]]
            if any(p is None for p in parts) or any(
                a[0][1] + 1 != b[0][0] for a, b in zip(parts, parts[1:])
            ):
                state[t] = None
                continue
            value = parts[0][1]
            if tab is not None:
                for p in parts[1:]:
                    value = int(tab[value, p[1]])
            state[t] = ((parts[0][0][0], t), value)
    return state


def kary_coverage(layers: Sequence[Iterable[int]], length: int) -> int:
    """Number of leading positions whose held interval starts at 0 (the program's frontier c)."""
    held = kary_scan([0] * length, layers)
    c = 0
    while c < length and held[c] is not None and held[c][0][0] == 0:
        c += 1
    return c


# Position-dependent interval programs. A layer holds a set of intervals at each position (all
# ending at or before that position). A route for a target interval is an ordered tuple of
# parts (source position, interval held there) whose intervals tile the target, oldest first.
# A program may admit several routes for one output; the model may use any of them.

Part = tuple[int, Interval]
Route = tuple[Part, ...]


def check_route(route: Route, target: Interval) -> None:
    """Raise ValueError unless the parts tile `target` in order and respect causality."""
    if not route:
        raise ValueError("empty route")
    if route[0][1][0] != target[0] or route[-1][1][1] != target[1]:
        raise ValueError("route does not cover the target")
    for (_, a), (_, b) in zip(route, route[1:]):
        if a[1] + 1 != b[0]:
            raise ValueError("parts are not adjacent")
    for position, (i, j) in route:
        if not i <= j <= position:
            raise ValueError("a part must be a nonempty interval ending at or before its position")


def window_holdings(position: int, widths: Iterable[int]) -> set[Interval]:
    """Intervals [max(0, p - w + 1), p] for each width w: what a w-token window can hold."""
    return {(max(0, position - w + 1), position) for w in widths}


def binary_prefix_routes(t: int, held) -> list[Route]:
    """All routes for [0, t] with at most two parts: the held interval [0, t] at t itself, or
    [0, j] held at j followed by [j + 1, t] held at t. `held(p)` gives the intervals at p."""
    routes: list[Route] = []
    if (0, t) in held(t):
        routes.append(((t, (0, t)),))
    for j in range(t):
        if (0, j) in held(j) and (j + 1, t) in held(t):
            routes.append(((j, (0, j)), (t, (j + 1, t))))
    for r in routes:
        check_route(r, (0, t))
    return routes


def route_value(route: Route, value, tab) -> int:
    """Ordered product of value(position, interval) over the route's parts."""
    out = int(value(*route[0]))
    for part in route[1:]:
        out = int(tab[out, value(*part)])
    return out


def prefix_coverage(held, length: int) -> int:
    """Leading positions t whose prefix [0, t] has a binary route (binary_prefix_routes)."""
    c = 0
    while c < length and binary_prefix_routes(c, held):
        c += 1
    return c


def held_from_suffix_probes(probes: dict, threshold: float = 0.9):
    """held(p) from suffix-interval probe accuracies: probes[p][i] is the accuracy for [i, p]."""
    table = {
        int(p): {(i, int(p)) for i, a in enumerate(accs) if a >= threshold}
        for p, accs in probes.items()
    }
    return lambda p: table.get(p, set())


def prefix_routes(t: int, held, reads=None, max_parts: int = 2) -> list[Route]:
    """All routes for [0, t]: ordered parts (q, [i, q]) with [i, q] in held(q), tiling [0, t],
    at most `max_parts` parts, the last at q = t. If `reads(t)` is given, every part's position
    must be in it (t itself is always allowed)."""
    allowed = None if reads is None else set(reads(t)) | {t}
    routes: list[Route] = []

    def extend(end: int, parts: list):
        # parts so far tile [end + 1, t]; prepend parts ending at `end`
        if end < 0:
            routes.append(tuple(parts))
            return
        if len(parts) == max_parts:
            return
        q = end
        if allowed is not None and q not in allowed:
            return
        for (i, j) in held(q):
            if j == q:
                extend(i - 1, [(q, (i, j))] + parts)

    if allowed is None or t in allowed:
        for (i, j) in held(t):
            if j == t:
                extend(i - 1, [(t, (i, j))])
    for r in routes:
        check_route(r, (0, t))
    return routes


def route_coverage(held, length: int, reads=None, max_parts: int = 2) -> int:
    """Leading positions with at least one route (prefix_routes)."""
    c = 0
    while c < length and prefix_routes(c, held, reads, max_parts):
        c += 1
    return c
