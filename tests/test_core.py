from __future__ import annotations

import unittest

from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.hybrid_search import AdaptiveHybridQAOASearch, SearchConfig
from src.quantum.permutation_qaoa import PermutationQAOASolver, QAOAConfig
from src.utils.route import Segment, route_cost, segment_boundaries, segment_nodes, validate_route


class TestCore(unittest.TestCase):
    def test_route_generation_and_two_opt(self):
        tsp = generate_euclidean_tsp(8, seed=1)
        route = nearest_neighbor_route(tsp.distance_matrix)
        self.assertTrue(validate_route(route, 8))
        c0 = route_cost(route, tsp.distance_matrix)
        improved, c1, _ = two_opt(route, tsp.distance_matrix, max_passes=10)
        self.assertTrue(validate_route(improved, 8))
        self.assertLessEqual(c1, c0 + 1e-9)

    def test_permutation_qaoa_valid_order(self):
        tsp = generate_euclidean_tsp(7, seed=2)
        route = nearest_neighbor_route(tsp.distance_matrix)
        segment = Segment(start=1, k=4)
        nodes = segment_nodes(route, segment)
        left, right = segment_boundaries(route, segment)
        solver = PermutationQAOASolver(seed=3)
        result = solver.solve(nodes, left, right, tsp.distance_matrix, QAOAConfig(name="test", p=1, shots=64, maxiter=5, k=4))
        self.assertTrue(result.valid)
        self.assertEqual(set(result.best_order), set(nodes))

    def test_hybrid_search_not_worse_than_preprocessed(self):
        tsp = generate_euclidean_tsp(10, seed=5)
        search = AdaptiveHybridQAOASearch(
            operators=["long_edge", "high_contribution", "random"],
            qaoa_configs=[QAOAConfig(name="test", p=1, shots=64, maxiter=5, k=4)],
            search_config=SearchConfig(max_iterations=5, qaoa_budget=3, seed=5),
        )
        result = search.run(tsp.distance_matrix, two_opt_max_passes=5)
        self.assertTrue(validate_route(result.best_route, 10))
        self.assertLessEqual(result.best_cost, result.preprocessed_cost + 1e-9)


if __name__ == "__main__":
    unittest.main()
