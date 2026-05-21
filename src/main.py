from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import pandas as pd
import yaml

from src.data.tsp_generator import generate_euclidean_tsp
from src.hybrid.large_quantum_search import LargeQuantumSearchConfig, LargeTSPQuantumMoveSearch
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig, QiskitUnavailableError


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_large_search_from_config(cfg: dict) -> LargeTSPQuantumMoveSearch:
    seed = cfg.get("seed", 42)
    q = cfg.get("large_quantum", {})
    search_cfg = LargeQuantumSearchConfig(
        max_iterations=int(q.get("max_iterations", 20)),
        two_opt_preprocess_passes=int(cfg.get("initialization", {}).get("two_opt_preprocess_passes", 1)),
        candidate_pool_size=int(q.get("candidate_pool_size", 14)),
        sample_pool=int(q.get("sample_pool", 5000)),
        exploration_c=float(q.get("exploration_c", 1.10)),
        discount_rho=float(q.get("discount_rho", 0.25)),
        seed=seed,
        require_qiskit=bool(q.get("require_qiskit", True)),
        max_qaoa_calls=int(q.get("max_qaoa_calls", 12)),
        min_candidate_moves_for_qaoa=int(q.get("min_candidate_moves_for_qaoa", 4)),
        min_positive_moves_for_qaoa=int(q.get("min_positive_moves_for_qaoa", 2)),
        min_best_move_gain=float(q.get("min_best_move_gain", 1e-9)),
        min_exact_gain_for_qaoa=float(q.get("min_exact_gain_for_qaoa", 1e-9)),
        min_greedy_exact_gap_for_qaoa=float(q.get("min_greedy_exact_gap_for_qaoa", -1.0)),
        exact_max_moves=int(q.get("exact_max_moves", 18)),
    )
    qaoa_configs = [MoveQAOAConfig(**item) for item in cfg.get("move_qaoa_configs", [])]
    operators = cfg.get("operators", ["gain", "long_edge", "hybrid", "random"])
    return LargeTSPQuantumMoveSearch(operators=operators, qaoa_configs=qaoa_configs, config=search_cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-TSP adaptive hybrid Qiskit-QAOA move-selection solver")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--output", default="results/csv/large_qaoa_summary.csv", help="Output summary CSV")
    parser.add_argument("--history", default="results/csv/large_qaoa_history.csv", help="Output history CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    inst_cfg = cfg.get("instance", {})
    n_cities = int(inst_cfg.get("n_cities", 60))
    scale = float(inst_cfg.get("coordinate_scale", 100.0))
    tsp = generate_euclidean_tsp(n_cities=n_cities, seed=seed, scale=scale)

    search = build_large_search_from_config(cfg)
    try:
        result = search.run(tsp.distance_matrix)
    except QiskitUnavailableError as exc:
        raise SystemExit(
            "Qiskit is not installed, so the real quantum workflow cannot run.\n"
            "Install dependencies first:\n"
            "  python -m pip install -r requirements.txt\n\n"
            f"Original error: {exc}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result.summary()]).to_csv(output, index=False)

    history_path = Path(args.history)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(h) for h in result.history]).to_csv(history_path, index=False)

    print(json.dumps(result.summary(), indent=2))
    print(f"Saved summary to {output}")
    print(f"Saved history to {history_path}")


if __name__ == "__main__":
    main()
