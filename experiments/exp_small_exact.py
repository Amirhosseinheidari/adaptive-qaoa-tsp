from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import pandas as pd

from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.data.tsp_generator import generate_euclidean_tsp
from src.evaluation.metrics import brute_force_optimal, percent_gap
from src.hybrid.hybrid_search import AdaptiveHybridQAOASearch, SearchConfig
from src.quantum.permutation_qaoa import QAOAConfig
from src.utils.route import route_cost


def run() -> None:
    rows = []
    hist_rows = []
    qaoa_configs = [
        QAOAConfig(name="p1_s256_k4", p=1, shots=256, maxiter=25, k=4),
        QAOAConfig(name="p2_s384_k4", p=2, shots=384, maxiter=35, k=4),
    ]
    operators = ["long_edge", "high_contribution", "regret", "stagnation", "random"]

    for n in [5, 6, 7, 8]:
        for seed in [1, 2, 3]:
            tsp = generate_euclidean_tsp(n, seed=seed)
            opt_route, opt_cost = brute_force_optimal(tsp.distance_matrix)
            nn = nearest_neighbor_route(tsp.distance_matrix)
            nn_cost = route_cost(nn, tsp.distance_matrix)
            opt2_route, opt2_cost, _ = two_opt(nn, tsp.distance_matrix, max_passes=30)

            search = AdaptiveHybridQAOASearch(
                operators=operators,
                qaoa_configs=qaoa_configs,
                search_config=SearchConfig(max_iterations=25, qaoa_budget=12, seed=seed),
            )
            result = search.run(tsp.distance_matrix, initial_route=nn, two_opt_max_passes=10)

            for method, cost in [
                ("nearest_neighbor", nn_cost),
                ("two_opt", opt2_cost),
                ("adaptive_qaoa", result.best_cost),
                ("optimal", opt_cost),
            ]:
                rows.append({
                    "n": n,
                    "seed": seed,
                    "method": method,
                    "cost": cost,
                    "gap_to_opt_pct": percent_gap(cost, opt_cost),
                    "qaoa_calls": result.qaoa_calls if method == "adaptive_qaoa" else 0,
                })
            for h in result.history:
                d = asdict(h)
                d.update({"n": n, "seed": seed})
                hist_rows.append(d)

    out_dir = Path("results/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "small_exact_results.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(out_dir / "small_exact_history.csv", index=False)
    print("Saved results/csv/small_exact_results.csv")
    print(pd.DataFrame(rows).groupby("method")["gap_to_opt_pct"].mean())


if __name__ == "__main__":
    run()
