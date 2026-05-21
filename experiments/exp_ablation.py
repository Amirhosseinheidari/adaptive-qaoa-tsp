from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.classical.nearest_neighbor import nearest_neighbor_route
from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.hybrid_search import AdaptiveHybridQAOASearch, SearchConfig
from src.quantum.permutation_qaoa import QAOAConfig


def run() -> None:
    rows = []
    configs = [QAOAConfig(name="p1_s384_k4", p=1, shots=384, maxiter=30, k=4)]
    variants = {
        "all_operators": ["long_edge", "high_contribution", "regret", "stagnation", "random"],
        "no_high_contribution": ["long_edge", "regret", "stagnation", "random"],
        "only_long_edge": ["long_edge"],
        "random_only": ["random"],
    }

    for n in [20, 30]:
        for seed in [101, 202, 303]:
            tsp = generate_euclidean_tsp(n, seed=seed)
            nn = nearest_neighbor_route(tsp.distance_matrix)
            for name, ops in variants.items():
                search = AdaptiveHybridQAOASearch(
                    operators=ops,
                    qaoa_configs=configs,
                    search_config=SearchConfig(max_iterations=30, qaoa_budget=12, seed=seed),
                )
                result = search.run(tsp.distance_matrix, initial_route=nn, two_opt_max_passes=15)
                s = result.summary()
                s.update({"n": n, "seed": seed, "variant": name})
                rows.append(s)

    out_dir = Path("results/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_results.csv", index=False)
    print("Saved results/csv/ablation_results.csv")
    print(df.groupby("variant")[["best_cost", "qaoa_calls", "wasted_qaoa_calls"]].mean())


if __name__ == "__main__":
    run()
