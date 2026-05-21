from __future__ import annotations

from typing import List
import numpy as np


def nearest_neighbor_route(distance_matrix: np.ndarray, start: int = 0) -> List[int]:
    n = distance_matrix.shape[0]
    if not 0 <= start < n:
        raise ValueError("invalid start city")
    unvisited = set(range(n))
    route = [start]
    unvisited.remove(start)
    current = start
    while unvisited:
        nxt = min(unvisited, key=lambda j: float(distance_matrix[current, j]))
        route.append(int(nxt))
        unvisited.remove(nxt)
        current = int(nxt)
    return route
