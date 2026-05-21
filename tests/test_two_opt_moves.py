from __future__ import annotations

import unittest
import numpy as np

from src.data.tsp_generator import generate_euclidean_tsp
from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt_moves import (
    apply_compatible_moves,
    apply_two_opt_move,
    exact_move_subset_selection,
    generate_two_opt_candidates,
    moves_conflict,
)
from src.utils.route import route_cost, validate_route


class TestTwoOptMoves(unittest.TestCase):
    def test_generated_moves_preserve_valid_route(self):
        tsp = generate_euclidean_tsp(30, seed=1)
        route = nearest_neighbor_route(tsp.distance_matrix)
        moves = generate_two_opt_candidates(route, tsp.distance_matrix, max_candidates=8, operator="gain")
        self.assertGreater(len(moves), 0)
        new_route = apply_two_opt_move(route, moves[0])
        self.assertTrue(validate_route(new_route, 30))

    def test_compatible_moves_preserve_city_set(self):
        tsp = generate_euclidean_tsp(40, seed=2)
        route = nearest_neighbor_route(tsp.distance_matrix)
        moves = generate_two_opt_candidates(route, tsp.distance_matrix, max_candidates=10, operator="hybrid")
        selected = []
        for idx, mv in enumerate(moves):
            if all(not moves_conflict(mv, moves[j]) for j in selected):
                selected.append(idx)
        new_route = apply_compatible_moves(route, [moves[i] for i in selected])
        self.assertTrue(validate_route(new_route, 40))
        self.assertEqual(set(new_route), set(route))

    def test_exact_selection_returns_indices(self):
        tsp = generate_euclidean_tsp(25, seed=3)
        route = nearest_neighbor_route(tsp.distance_matrix)
        moves = generate_two_opt_candidates(route, tsp.distance_matrix, max_candidates=6, operator="gain")
        idx = exact_move_subset_selection(moves, max_enumeration_qubits=8)
        self.assertTrue(all(0 <= i < len(moves) for i in idx))


if __name__ == "__main__":
    unittest.main()
