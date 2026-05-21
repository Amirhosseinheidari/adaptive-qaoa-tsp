from __future__ import annotations

from typing import List
import numpy as np


class ORToolsUnavailableError(RuntimeError):
    pass


def solve_tsp_ortools(distance_matrix: np.ndarray, time_limit_seconds: int = 5, scale: int = 1000) -> List[int]:
    """Optional OR-Tools TSP baseline.

    The project does not require OR-Tools, but this baseline is useful for a
    strong final report. Install with: pip install ortools
    """

    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ORToolsUnavailableError("Install optional dependency with: pip install ortools") from exc

    n = int(distance_matrix.shape[0])
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    dist = np.asarray(distance_matrix, dtype=float)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(round(float(dist[from_node, to_node]) * scale))

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.seconds = int(time_limit_seconds)

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        raise RuntimeError("OR-Tools failed to find a solution")

    route: List[int] = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        route.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    return route
