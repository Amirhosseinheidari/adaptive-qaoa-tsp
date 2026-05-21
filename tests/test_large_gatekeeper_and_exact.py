from __future__ import annotations

import unittest

from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.large_quantum_search import LargeQuantumSearchConfig, LargeTSPQuantumMoveSearch
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig


class TestLargeGatekeeperAndExact(unittest.TestCase):
    def test_history_contains_exact_diagnostic_and_skip_reason(self):
        tsp = generate_euclidean_tsp(35, seed=8)
        search = LargeTSPQuantumMoveSearch(
            operators=["gain"],
            qaoa_configs=[MoveQAOAConfig(name="tiny", p=1, shots=16, maxiter=1, num_moves=6, restarts=1)],
            config=LargeQuantumSearchConfig(
                max_iterations=3,
                two_opt_preprocess_passes=1,
                candidate_pool_size=6,
                sample_pool=300,
                require_qiskit=False,
                seed=8,
                min_greedy_exact_gap_for_qaoa=1e9,  # force gatekeeper skip after exact diagnostic
            ),
        )
        res = search.run(tsp.distance_matrix)
        self.assertEqual(len(res.history), 3)
        self.assertTrue(any(h.exact_cost is not None for h in res.history))
        self.assertTrue(all(h.qaoa_used is False for h in res.history))
        self.assertTrue(any(h.skip_reason for h in res.history))
        self.assertIn("exact_diagnostic_iterations", res.summary())


if __name__ == "__main__":
    unittest.main()
