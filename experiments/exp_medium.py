from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import pandas as pd

from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.hybrid_search import AdaptiveHybridQAOASearch, SearchConfig
from src.quantum.permutation_qaoa import QAOAConfig
from src.utils.route import route_cost


def run() -> None:
    rows = []
    hist_rows = []
    qaoa_configs = [
        QAOAConfig(name="p1_s256_k4", p=1, shots=256, maxiter=25, k=4),
        QAOAConfig(name="p1_s512_k4", p=1, shots=512, maxiter=35, k=4),
        QAOAConfig(name="p2_s512_k4", p=2, shots=512, maxiter=45, k=4),
    ]
    operators = ["long_edge", "high_contribution", "regret", "stagnation", "random"]

    for n in [10, 20, 30, 50]:
        for seed in [10, 20, 30]:
            tsp = generate_euclidean_tsp(n, seed=seed)
            nn = nearest_neighbor_route(tsp.distance_matrix)
            nn_cost = route_cost(nn, tsp.distance_matrix)
            opt2_route, opt2_cost, _ = two_opt(nn, tsp.distance_matrix, max_passes=50)

            search = AdaptiveHybridQAOASearch(
                operators=operators,
                qaoa_configs=qaoa_configs,
                search_config=SearchConfig(max_iterations=35, qaoa_budget=14, seed=seed),
            )
            result = search.run(tsp.distance_matrix, initial_route=nn, two_opt_max_passes=20)

            rows.extend([
                {"n": n, "seed": seed, "method": "nearest_neighbor", "cost": nn_cost, "qaoa_calls": 0},
                {"n": n, "seed": seed, "method": "two_opt", "cost": opt2_cost, "qaoa_calls": 0},
                {"n": n, "seed": seed, "method": "adaptive_qaoa", "cost": result.best_cost, "qaoa_calls": result.qaoa_calls},
            ])
            for h in result.history:
                d = asdict(h)
                d.update({"n": n, "seed": seed})
                hist_rows.append(d)

    out_dir = Path("results/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "medium_results.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(out_dir / "medium_history.csv", index=False)
    print("Saved results/csv/medium_results.csv")
    print(pd.DataFrame(rows).groupby(["n", "method"])["cost"].mean())


if __name__ == "__main__":
    run()
