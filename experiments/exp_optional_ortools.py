from __future__ import annotations

from src.data.tsp_generator import generate_euclidean_tsp
from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.classical.ortools_baseline import solve_tsp_ortools, ORToolsUnavailableError
from src.utils.route import route_cost


def main() -> None:
    tsp = generate_euclidean_tsp(75, seed=11)
    nn = nearest_neighbor_route(tsp.distance_matrix)
    nn_cost = route_cost(nn, tsp.distance_matrix)
    two, two_cost, _ = two_opt(nn, tsp.distance_matrix, max_passes=8)
    print({"nearest_neighbor": nn_cost, "limited_two_opt": two_cost})
    try:
        ort = solve_tsp_ortools(tsp.distance_matrix, time_limit_seconds=5)
        print({"ortools": route_cost(ort, tsp.distance_matrix)})
    except ORToolsUnavailableError as exc:
        print(str(exc))


if __name__ == "__main__":
    main()
