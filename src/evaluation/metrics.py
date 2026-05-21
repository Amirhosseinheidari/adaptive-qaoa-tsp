from __future__ import annotations

from itertools import permutations
from typing import Dict, Sequence, Tuple
import numpy as np

from src.utils.route import route_cost


def brute_force_optimal(distance_matrix: np.ndarray, start: int = 0) -> Tuple[list[int], float]:
    n = distance_matrix.shape[0]
    if n > 10:
        raise ValueError("brute_force_optimal is intended for n <= 10")
    cities = [i for i in range(n) if i != start]
    best_route = None
    best_cost = float("inf")
    for perm in permutations(cities):
        route = [start] + list(perm)
        cost = route_cost(route, distance_matrix)
        if cost < best_cost:
            best_route = route
            best_cost = cost
    assert best_route is not None
    return best_route, float(best_cost)


def percent_gap(cost: float, reference: float) -> float:
    return 100.0 * (cost - reference) / max(reference, 1e-12)


def summarize_costs(**costs: float) -> Dict[str, float]:
    return {k: float(v) for k, v in costs.items()}
