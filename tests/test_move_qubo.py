from __future__ import annotations

import unittest

from src.data.tsp_generator import generate_euclidean_tsp
from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt_moves import generate_two_opt_candidates, moves_conflict
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig, build_move_selection_qubo


class TestMoveQUBO(unittest.TestCase):
    def test_qubo_penalizes_conflicts(self):
        tsp = generate_euclidean_tsp(35, seed=4)
        route = nearest_neighbor_route(tsp.distance_matrix)
        moves = generate_two_opt_candidates(route, tsp.distance_matrix, max_candidates=8, operator="gain")
        cfg = MoveQAOAConfig(name="test", num_moves=len(moves))
        qubo = build_move_selection_qubo(moves, cfg)
        self.assertEqual(len(qubo.linear), len(moves))
        self.assertEqual(qubo.quadratic.shape, (len(moves), len(moves)))
        # If any conflicting pair exists, selecting both should be more expensive
        # than selecting the better single move under the strong conflict penalty.
        for i in range(len(moves)):
            for j in range(i + 1, len(moves)):
                if moves_conflict(moves[i], moves[j]):
                    both = [0] * len(moves)
                    both[i] = both[j] = 1
                    one_i = [0] * len(moves); one_i[i] = 1
                    one_j = [0] * len(moves); one_j[j] = 1
                    self.assertGreater(qubo.energy_from_bits(both), min(qubo.energy_from_bits(one_i), qubo.energy_from_bits(one_j)))
                    return
        self.skipTest("No conflicting pair generated for this random instance")


if __name__ == "__main__":
    unittest.main()
