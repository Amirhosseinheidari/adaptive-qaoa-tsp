from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np
from src.utils.route import route_cost


def two_opt(route: Sequence[int], distance_matrix: np.ndarray, max_passes: int = 50) -> Tuple[List[int], float, int]:
    """Classic 2-opt local search for a cyclic TSP route.

    Returns improved route, cost, number of accepted moves.
    """
    route = list(route)
    n = len(route)
    if n < 4:
        return route, route_cost(route, distance_matrix), 0

    accepted = 0
    best_cost = route_cost(route, distance_matrix)

    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                # Avoid breaking the same cyclic edge between last and first.
                if i == 0 and j == n - 1:
                    continue
                a, b = route[i], route[(i + 1) % n]
                c, d = route[j], route[(j + 1) % n]
                old = distance_matrix[a, b] + distance_matrix[c, d]
                new = distance_matrix[a, c] + distance_matrix[b, d]
                if new + 1e-12 < old:
                    route[i + 1 : j + 1] = reversed(route[i + 1 : j + 1])
                    best_cost += float(new - old)
                    accepted += 1
                    improved = True
        if not improved:
            break

    # Recompute to avoid accumulated floating-point drift.
    return route, route_cost(route, distance_matrix), accepted
