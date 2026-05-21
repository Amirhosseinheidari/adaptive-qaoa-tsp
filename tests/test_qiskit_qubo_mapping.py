from __future__ import annotations

import unittest
import numpy as np

from src.quantum.qiskit_move_qaoa import MoveQUBO, qubo_to_ising


class TestQUBOToIsingMapping(unittest.TestCase):
    def test_ising_energy_matches_qubo_up_to_normalization(self):
        linear = np.array([-1.0, 0.25, -0.5], dtype=float)
        quadratic = np.zeros((3, 3), dtype=float)
        quadratic[0, 1] = quadratic[1, 0] = 2.0
        quadratic[1, 2] = quadratic[2, 1] = -0.75
        qubo = MoveQUBO(linear=linear, quadratic=quadratic, offset=0.3, conflict_penalty=2.0, gain_scale=1.0)
        ising = qubo_to_ising(qubo, normalize=True)
        for mask in range(1 << 3):
            bits = [(mask >> q) & 1 for q in range(3)]
            z = np.array([1.0 if b == 0 else -1.0 for b in bits])
            ising_energy = ising.constant + float(np.dot(ising.h, z))
            for i in range(3):
                for j in range(i + 1, 3):
                    ising_energy += float(ising.J[i, j] * z[i] * z[j])
            self.assertAlmostEqual(ising_energy * ising.scale, qubo.energy_from_bits(bits), places=9)

    def test_qiskit_module_no_full_diagonal_import(self):
        from pathlib import Path
        source = Path("src/quantum/qiskit_move_qaoa.py").read_text(encoding="utf-8")
        self.assertNotIn("circuit.library import Diagonal", source)
        self.assertNotIn("append(Diagonal", source)
        self.assertIn("qc.rzz", source)
        self.assertIn("qc.rz", source)


if __name__ == "__main__":
    unittest.main()
