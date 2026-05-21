from __future__ import annotations

import unittest

from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.large_quantum_search import LargeQuantumSearchConfig, LargeTSPQuantumMoveSearch
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig


class TestLargeSearchSmoke(unittest.TestCase):
    def test_large_search_classical_fallback_smoke(self):
        tsp = generate_euclidean_tsp(30, seed=5)
        search = LargeTSPQuantumMoveSearch(
            operators=["gain", "random"],
            qaoa_configs=[MoveQAOAConfig(name="tiny", p=1, shots=16, maxiter=1, num_moves=4, restarts=1)],
            config=LargeQuantumSearchConfig(max_iterations=2, two_opt_preprocess_passes=1, candidate_pool_size=4, sample_pool=200, require_qiskit=False, seed=5),
        )
        res = search.run(tsp.distance_matrix)
        self.assertEqual(len(res.best_route), 30)
        self.assertLessEqual(res.best_cost, res.preprocessed_cost + 1e-9)


if __name__ == "__main__":
    unittest.main()
