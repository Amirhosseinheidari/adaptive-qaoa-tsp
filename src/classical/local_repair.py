from __future__ import annotations

from itertools import permutations
from typing import List, Sequence, Tuple
import numpy as np

from src.utils.route import (
    Segment,
    route_cost,
    replace_segment,
    segment_boundaries,
    segment_nodes,
    segment_path_cost,
)


def cheap_classical_repair(route: Sequence[int], segment: Segment, distance_matrix: np.ndarray) -> Tuple[List[int], float, bool]:
    """Cheap local repair used as a fair local baseline.

    It tries the original order plus all single reversals inside the segment. This is deliberately
    cheaper than full permutation enumeration, so QAOA can be measured by its marginal gain over
    a lightweight local repair rather than over a perfect tiny-subproblem oracle.
    """
    old_route = list(route)
    old_cost = route_cost(old_route, distance_matrix)
    nodes = segment_nodes(old_route, segment)
    best_order = list(nodes)
    left, right = segment_boundaries(old_route, segment)
    best_local = segment_path_cost(left, best_order, right, distance_matrix)

    k = len(nodes)
    for i in range(k):
        for j in range(i + 1, k):
            candidate = list(nodes)
            candidate[i : j + 1] = reversed(candidate[i : j + 1])
            local_cost = segment_path_cost(left, candidate, right, distance_matrix)
            if local_cost + 1e-12 < best_local:
                best_local = local_cost
                best_order = candidate

    repaired = replace_segment(old_route, segment, best_order)
    repaired_cost = route_cost(repaired, distance_matrix)
    return repaired, repaired_cost, repaired_cost + 1e-12 < old_cost


def exact_segment_repair(route: Sequence[int], segment: Segment, distance_matrix: np.ndarray) -> Tuple[List[int], float, bool]:
    """Exact local oracle for tiny segments. Useful for evaluation, not as the main cheap repair."""
    old_route = list(route)
    old_cost = route_cost(old_route, distance_matrix)
    nodes = segment_nodes(old_route, segment)
    left, right = segment_boundaries(old_route, segment)
    best_order = list(nodes)
    best_local = segment_path_cost(left, best_order, right, distance_matrix)

    for perm in permutations(nodes):
        local_cost = segment_path_cost(left, perm, right, distance_matrix)
        if local_cost + 1e-12 < best_local:
            best_local = local_cost
            best_order = list(perm)

    repaired = replace_segment(old_route, segment, best_order)
    repaired_cost = route_cost(repaired, distance_matrix)
    return repaired, repaired_cost, repaired_cost + 1e-12 < old_cost
