from __future__ import annotations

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
    qaoa_configs = [
        QAOAConfig(name="p1_s256_k4", p=1, shots=256, maxiter=25, k=4),
        QAOAConfig(name="p2_s512_k4", p=2, shots=512, maxiter=40, k=4),
    ]

    variants = {
        "adaptive_classical_no_qaoa": {
            "operators": ["long_edge", "high_contribution", "regret", "stagnation", "random"],
            "qaoa_budget": 0,
        },
        "random_qaoa_repair": {
            "operators": ["random"],
            "qaoa_budget": 12,
        },
        "fixed_long_edge_qaoa": {
            "operators": ["long_edge"],
            "qaoa_budget": 12,
        },
        "adaptive_qaoa_repair": {
            "operators": ["long_edge", "high_contribution", "regret", "stagnation", "random"],
            "qaoa_budget": 12,
        },
    }

    for n in [15, 25, 40]:
        for seed in [11, 22, 33]:
            tsp = generate_euclidean_tsp(n, seed=seed)
            nn = nearest_neighbor_route(tsp.distance_matrix)
            nn_cost = route_cost(nn, tsp.distance_matrix)
            route_2opt, cost_2opt, _ = two_opt(nn, tsp.distance_matrix, max_passes=40)
            rows.append({"n": n, "seed": seed, "method": "nearest_neighbor", "cost": nn_cost, "qaoa_calls": 0, "wasted_qaoa_calls": 0})
            rows.append({"n": n, "seed": seed, "method": "two_opt", "cost": cost_2opt, "qaoa_calls": 0, "wasted_qaoa_calls": 0})

            for method, params in variants.items():
                search = AdaptiveHybridQAOASearch(
                    operators=params["operators"],
                    qaoa_configs=qaoa_configs,
                    search_config=SearchConfig(
                        max_iterations=30,
                        qaoa_budget=params["qaoa_budget"],
                        seed=seed,
                        classical_strong_improvement=0.006,
                    ),
                )
                result = search.run(tsp.distance_matrix, initial_route=nn, two_opt_max_passes=20)
                rows.append({
                    "n": n,
                    "seed": seed,
                    "method": method,
                    "cost": result.best_cost,
                    "qaoa_calls": result.qaoa_calls,
                    "wasted_qaoa_calls": result.wasted_qaoa_calls,
                    "validity_rate": result.summary()["qaoa_validity_rate"],
                    "mean_marginal_qaoa_gain": result.summary()["mean_marginal_qaoa_gain"],
                })

    out_dir = Path("results/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    print("Saved results/csv/baseline_comparison.csv")
    print(df.groupby("method")[["cost", "qaoa_calls", "wasted_qaoa_calls"]].mean())


if __name__ == "__main__":
    run()
