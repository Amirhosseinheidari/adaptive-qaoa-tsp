from __future__ import annotations


def operator_reward(old_cost: float, accepted_cost: float, runtime: float, runtime_weight: float = 0.002) -> float:
    improvement_ratio = max(0.0, old_cost - accepted_cost) / max(old_cost, 1e-12)
    return improvement_ratio - runtime_weight * runtime


def qaoa_marginal_reward(
    old_cost: float,
    classical_cost: float,
    qaoa_cost: float,
    runtime: float,
    is_valid: bool,
    runtime_weight: float = 0.003,
    invalid_penalty: float = 0.15,
) -> float:
    if not is_valid:
        return -invalid_penalty
    marginal_gain = max(0.0, classical_cost - qaoa_cost) / max(old_cost, 1e-12)
    total_gain = max(0.0, old_cost - qaoa_cost) / max(old_cost, 1e-12)
    return marginal_gain + 0.25 * total_gain - runtime_weight * runtime
