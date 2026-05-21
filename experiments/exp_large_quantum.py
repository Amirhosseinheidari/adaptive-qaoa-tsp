from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import pandas as pd

from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.large_quantum_search import LargeQuantumSearchConfig, LargeTSPQuantumMoveSearch
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig


def main() -> None:
    out_dir = Path("results/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = []
    for n in [30, 50, 75, 100]:
        for seed in [1, 2, 3, 4, 5]:
            tsp = generate_euclidean_tsp(n, seed=seed)
            search = LargeTSPQuantumMoveSearch(
                operators=["gain", "long_edge", "hybrid", "random"],
                qaoa_configs=[
                    MoveQAOAConfig(name="rz_rzz_p1_m10_s512", p=1, shots=512, maxiter=35, num_moves=10, restarts=2),
                    MoveQAOAConfig(name="rz_rzz_p1_m12_s1024", p=1, shots=1024, maxiter=45, num_moves=12, restarts=2),
                    MoveQAOAConfig(name="rz_rzz_p2_m10_s1024", p=2, shots=1024, maxiter=55, num_moves=10, restarts=2),
                ],
                config=LargeQuantumSearchConfig(max_iterations=12, two_opt_preprocess_passes=1, candidate_pool_size=14, sample_pool=5000, max_qaoa_calls=8, exact_max_moves=18, seed=seed, require_qiskit=True),
            )
            result = search.run(tsp.distance_matrix)
            summary = result.summary()
            summary.update({"seed": seed, "n": n})
            rows.append(summary)
            for h in result.history:
                r = asdict(h)
                r.update({"seed": seed, "n": n})
                histories.append(r)
            print(summary)
    summary_path = out_dir / "large_quantum_summary_20_instances.csv"
    history_path = out_dir / "large_quantum_history_20_instances.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    pd.DataFrame(histories).to_csv(history_path, index=False)
    print(f"Saved 20-instance benchmark summary to {summary_path}")
    print(f"Saved 20-instance benchmark history to {history_path}")


if __name__ == "__main__":
    main()
