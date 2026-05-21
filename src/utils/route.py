from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple
import numpy as np


Route = List[int]


@dataclass(frozen=True)
class Segment:
    """A contiguous cyclic route segment to be reordered.

    start: index of first internal city in the route list.
    k: number of internal cities to reorder.
    The route is represented without repeating the depot at the end.
    Boundaries are cyclic: left = route[start-1], right = route[(start+k) % n].
    """

    start: int
    k: int

    def positions(self, n: int) -> List[int]:
        return [(self.start + i) % n for i in range(self.k)]

    def key(self, n: int) -> Tuple[int, int]:
        return (self.start % n, self.k)


def validate_route(route: Sequence[int], n: int | None = None) -> bool:
    if n is None:
        n = len(route)
    return len(route) == n and set(route) == set(range(n))


def route_cost(route: Sequence[int], distance_matrix: np.ndarray) -> float:
    if len(route) == 0:
        return 0.0
    cost = 0.0
    n = len(route)
    for i in range(n):
        cost += float(distance_matrix[route[i], route[(i + 1) % n]])
    return cost


def edge_lengths(route: Sequence[int], distance_matrix: np.ndarray) -> np.ndarray:
    n = len(route)
    return np.array([distance_matrix[route[i], route[(i + 1) % n]] for i in range(n)], dtype=float)


def rotate_route_to_start(route: Sequence[int], start_city: int = 0) -> Route:
    route = list(route)
    if start_city not in route:
        return route
    idx = route.index(start_city)
    return route[idx:] + route[:idx]


def replace_segment(route: Sequence[int], segment: Segment, new_internal_order: Sequence[int]) -> Route:
    route = list(route)
    n = len(route)
    if len(new_internal_order) != segment.k:
        raise ValueError("new_internal_order length must match segment.k")
    if len(set(new_internal_order)) != len(new_internal_order):
        raise ValueError("new_internal_order contains duplicate cities")
    positions = segment.positions(n)
    old_nodes = {route[p] for p in positions}
    if set(new_internal_order) != old_nodes:
        raise ValueError("new_internal_order must contain exactly the segment cities")
    out = list(route)
    for p, city in zip(positions, new_internal_order):
        out[p] = int(city)
    return out


def segment_nodes(route: Sequence[int], segment: Segment) -> List[int]:
    n = len(route)
    return [route[p] for p in segment.positions(n)]


def segment_boundaries(route: Sequence[int], segment: Segment) -> Tuple[int, int]:
    n = len(route)
    left = route[(segment.start - 1) % n]
    right = route[(segment.start + segment.k) % n]
    return left, right


def segment_path_cost(left: int, internal: Sequence[int], right: int, distance_matrix: np.ndarray) -> float:
    if len(internal) == 0:
        return float(distance_matrix[left, right])
    cost = float(distance_matrix[left, internal[0]])
    for a, b in zip(internal[:-1], internal[1:]):
        cost += float(distance_matrix[a, b])
    cost += float(distance_matrix[internal[-1], right])
    return cost


def city_contributions(route: Sequence[int], distance_matrix: np.ndarray) -> np.ndarray:
    n = len(route)
    contrib = np.zeros(n, dtype=float)
    for i in range(n):
        prev_city = route[(i - 1) % n]
        city = route[i]
        next_city = route[(i + 1) % n]
        contrib[i] = (
            distance_matrix[prev_city, city]
            + distance_matrix[city, next_city]
            - distance_matrix[prev_city, next_city]
        )
    return contrib
