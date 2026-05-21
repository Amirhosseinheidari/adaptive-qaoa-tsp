from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import pandas as pd

from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.large_quantum_search import LargeQuantumSearchConfig, LargeTSPQuantumMoveSearch
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig


def main() -> None:
    """Smoke-test the large workflow without requiring Qiskit.

    This is not the quantum result. It checks the large-instance move generation,
    greedy fairness baseline, logging, and CSV output on machines before Qiskit
    is installed.
    """

    Path("results/csv").mkdir(parents=True, exist_ok=True)
    tsp = generate_euclidean_tsp(60, seed=7)
    search = LargeTSPQuantumMoveSearch(
        operators=["gain", "long_edge", "hybrid", "random"],
        qaoa_configs=[MoveQAOAConfig(name="smoke", p=1, shots=32, maxiter=1, num_moves=6, restarts=1)],
        config=LargeQuantumSearchConfig(max_iterations=4, two_opt_preprocess_passes=2, candidate_pool_size=6, sample_pool=800, seed=7, require_qiskit=False),
    )
    result = search.run(tsp.distance_matrix)
    pd.DataFrame([result.summary()]).to_csv("results/csv/large_classical_smoke_summary.csv", index=False)
    pd.DataFrame([asdict(h) for h in result.history]).to_csv("results/csv/large_classical_smoke_history.csv", index=False)
    print(result.summary())


if __name__ == "__main__":
    main()
