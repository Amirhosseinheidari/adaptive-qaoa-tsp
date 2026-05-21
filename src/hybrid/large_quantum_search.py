from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence
import time
import numpy as np

from src.adaptive.discounted_ucb import DiscountedUCB
from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.classical.two_opt_moves import (
    TwoOptMove,
    apply_compatible_moves,
    exact_move_subset_selection,
    generate_two_opt_candidates,
    greedy_compatible_selection,
)
from src.quantum.qiskit_move_qaoa import MoveQAOAConfig, QiskitMoveSelectionQAOA, QiskitUnavailableError
from src.utils.route import route_cost, validate_route


@dataclass
class LargeQuantumSearchConfig:
    max_iterations: int = 20
    two_opt_preprocess_passes: int = 1
    candidate_pool_size: int = 14
    sample_pool: int = 5000
    exploration_c: float = 1.1
    discount_rho: float = 0.25
    min_route_improvement: float = 1e-12
    seed: int | None = 42
    require_qiskit: bool = True
    # Quantum gatekeeper / budget controls.
    max_qaoa_calls: int = 12
    min_candidate_moves_for_qaoa: int = 4
    min_positive_moves_for_qaoa: int = 2
    min_best_move_gain: float = 1e-9
    min_exact_gain_for_qaoa: float = 1e-9
    min_greedy_exact_gap_for_qaoa: float = -1.0
    exact_max_moves: int = 18
    use_exact_as_diagnostic_only: bool = True


@dataclass
class LargeIterationLog:
    iteration: int
    operator: str
    qaoa_config: str
    old_cost: float
    greedy_cost: float
    exact_cost: float | None
    qaoa_cost: float | None
    accepted_cost: float
    qaoa_used: bool
    qaoa_skipped: bool
    skip_reason: str
    num_candidate_moves: int
    num_positive_moves: int
    num_selected_greedy_moves: int
    num_selected_exact_moves: int | None
    num_selected_qaoa_moves: int
    qaoa_runtime: float
    qaoa_backend: str
    qaoa_circuit_depth: int | None
    qaoa_two_qubit_terms: int | None
    marginal_qaoa_gain: float
    qaoa_gap_to_exact: float | None
    operator_reward: float
    config_reward: float | None
    note: str = ""


@dataclass
class LargeSearchResult:
    initial_route: List[int]
    initial_cost: float
    preprocessed_route: List[int]
    preprocessed_cost: float
    best_route: List[int]
    best_cost: float
    history: List[LargeIterationLog]
    total_runtime: float

    def summary(self) -> Dict[str, float | int]:
        qaoa_logs = [h for h in self.history if h.qaoa_used]
        skipped = [h for h in self.history if h.qaoa_skipped]
        marginal = [h.marginal_qaoa_gain for h in qaoa_logs]
        qaoa_gaps = [h.qaoa_gap_to_exact for h in qaoa_logs if h.qaoa_gap_to_exact is not None]
        exact_logs = [h for h in self.history if h.exact_cost is not None]
        greedy_exact_ties = [h for h in exact_logs if h.greedy_cost <= float(h.exact_cost) + 1e-9]
        return {
            "num_cities": len(self.best_route),
            "initial_cost": self.initial_cost,
            "preprocessed_cost": self.preprocessed_cost,
            "best_cost": self.best_cost,
            "improvement_over_initial_pct": 100.0 * (self.initial_cost - self.best_cost) / max(self.initial_cost, 1e-12),
            "improvement_over_preprocessed_pct": 100.0 * (self.preprocessed_cost - self.best_cost) / max(self.preprocessed_cost, 1e-12),
            "qaoa_calls": len(qaoa_logs),
            "qaoa_skipped_iterations": len(skipped),
            "exact_diagnostic_iterations": len(exact_logs),
            "greedy_matched_exact_iterations": len(greedy_exact_ties),
            "mean_marginal_qaoa_gain": float(np.mean(marginal)) if marginal else 0.0,
            "positive_marginal_qaoa_calls": int(sum(1 for x in marginal if x > 1e-12)),
            "mean_qaoa_gap_to_exact": float(np.mean(qaoa_gaps)) if qaoa_gaps else 0.0,
            "total_runtime": self.total_runtime,
        }


class LargeTSPQuantumMoveSearch:
    """Adaptive hybrid search for large TSP instances using Qiskit-QAOA.

    Large TSP route optimization is handled as an iterative route-improvement
    pipeline. In each iteration, a candidate set of 2-opt moves is generated.
    Greedy and exact classical selectors are measured on the same candidate set;
    QAOA is only called when the gatekeeper detects a non-trivial move-selection
    QUBO where quantum evaluation is worth spending budget.
    """

    def __init__(
        self,
        operators: Sequence[str],
        qaoa_configs: Sequence[MoveQAOAConfig],
        config: LargeQuantumSearchConfig | None = None,
    ):
        if not operators:
            raise ValueError("operators must not be empty")
        if not qaoa_configs:
            raise ValueError("qaoa_configs must not be empty")
        self.operators = list(operators)
        self.qaoa_configs = list(qaoa_configs)
        self.cfg = config or LargeQuantumSearchConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.operator_bandit = DiscountedUCB(self.operators, exploration_c=self.cfg.exploration_c, rho=self.cfg.discount_rho, seed=self.cfg.seed)
        self.config_bandit = DiscountedUCB(self.qaoa_configs, exploration_c=self.cfg.exploration_c, rho=self.cfg.discount_rho, seed=None if self.cfg.seed is None else self.cfg.seed + 71)
        self.qaoa = QiskitMoveSelectionQAOA(seed=None if self.cfg.seed is None else self.cfg.seed + 101)

    @staticmethod
    def _apply_indices(route: Sequence[int], moves: Sequence[TwoOptMove], indices: Sequence[int]) -> List[int]:
        return apply_compatible_moves(route, [moves[i] for i in indices])

    @staticmethod
    def _reward(old_cost: float, new_cost: float, runtime: float = 0.0) -> float:
        improvement = max(0.0, old_cost - new_cost) / max(old_cost, 1e-12)
        return float(improvement - 0.001 * runtime)

    def _gatekeeper_reason(
        self,
        moves: Sequence[TwoOptMove],
        old_cost: float,
        greedy_cost: float,
        exact_cost: float | None,
        qaoa_calls_used: int,
    ) -> str | None:
        positive = [mv for mv in moves if mv.gain > 1e-12]
        if qaoa_calls_used >= int(self.cfg.max_qaoa_calls):
            return "qaoa_budget_exhausted"
        if len(moves) < int(self.cfg.min_candidate_moves_for_qaoa):
            return "too_few_candidate_moves"
        if len(positive) < int(self.cfg.min_positive_moves_for_qaoa):
            return "too_few_positive_moves"
        if max((mv.gain for mv in moves), default=0.0) < float(self.cfg.min_best_move_gain):
            return "best_move_gain_below_threshold"
        if exact_cost is None:
            return "exact_diagnostic_unavailable"
        exact_gain = old_cost - exact_cost
        if exact_gain < float(self.cfg.min_exact_gain_for_qaoa):
            return "exact_gain_below_threshold"
        greedy_exact_gap = greedy_cost - exact_cost
        if greedy_exact_gap <= float(self.cfg.min_greedy_exact_gap_for_qaoa):
            return "greedy_already_matches_exact"
        return None

    def run(self, distance_matrix: np.ndarray, initial_route: Sequence[int] | None = None) -> LargeSearchResult:
        t0 = time.perf_counter()
        n = int(distance_matrix.shape[0])
        if n < 12:
            raise ValueError("This large quantum workflow is intended for n >= 12; use larger TSP instances.")
        if initial_route is None:
            initial_route = nearest_neighbor_route(distance_matrix, start=0)
        initial_route = list(initial_route)
        if not validate_route(initial_route, n):
            raise ValueError("invalid initial route")
        initial_cost = route_cost(initial_route, distance_matrix)

        current_route, current_cost, _ = two_opt(initial_route, distance_matrix, max_passes=self.cfg.two_opt_preprocess_passes)
        preprocessed_route = list(current_route)
        preprocessed_cost = current_cost
        best_route = list(current_route)
        best_cost = current_cost
        history: List[LargeIterationLog] = []
        qaoa_calls_used = 0

        max_config_moves = max(int(c.num_moves) for c in self.qaoa_configs)
        candidate_limit = min(int(self.cfg.candidate_pool_size), max_config_moves)

        for it in range(1, self.cfg.max_iterations + 1):
            operator = self.operator_bandit.select_arm()
            qcfg = self.config_bandit.select_arm()
            candidate_limit = min(int(self.cfg.candidate_pool_size), int(qcfg.num_moves))
            moves = generate_two_opt_candidates(
                current_route,
                distance_matrix,
                max_candidates=candidate_limit,
                operator=operator,
                rng=self.rng,
                sample_pool=self.cfg.sample_pool,
            )
            old_cost = current_cost
            note = ""
            if not moves:
                self.operator_bandit.update(operator, -0.01)
                history.append(LargeIterationLog(
                    iteration=it, operator=operator, qaoa_config=qcfg.name,
                    old_cost=old_cost, greedy_cost=old_cost, exact_cost=None, qaoa_cost=None, accepted_cost=old_cost,
                    qaoa_used=False, qaoa_skipped=True, skip_reason="no_moves",
                    num_candidate_moves=0, num_positive_moves=0, num_selected_greedy_moves=0, num_selected_exact_moves=None,
                    num_selected_qaoa_moves=0, qaoa_runtime=0.0, qaoa_backend="none",
                    qaoa_circuit_depth=None, qaoa_two_qubit_terms=None,
                    marginal_qaoa_gain=0.0, qaoa_gap_to_exact=None, operator_reward=-0.01, config_reward=None,
                    note="no_moves",
                ))
                continue

            positive_moves = int(sum(1 for mv in moves if mv.gain > 1e-12))

            # Classical greedy selector on the same candidate move set.
            greedy_indices = greedy_compatible_selection(moves)
            greedy_route = self._apply_indices(current_route, moves, greedy_indices)
            greedy_cost = route_cost(greedy_route, distance_matrix)

            # Exact classical selector for diagnostic comparison only, not used as
            # the primary route update. It measures the best possible subset for
            # this candidate QUBO so QAOA quality can be reported honestly.
            exact_indices: List[int] | None = None
            exact_cost: float | None = None
            try:
                exact_indices = exact_move_subset_selection(moves, max_enumeration_qubits=int(self.cfg.exact_max_moves))
                exact_route = self._apply_indices(current_route, moves, exact_indices)
                exact_cost = route_cost(exact_route, distance_matrix)
            except Exception as exc:
                note = f"exact_unavailable:{type(exc).__name__}"

            accepted_route = list(current_route)
            accepted_cost = current_cost
            if greedy_cost + self.cfg.min_route_improvement < accepted_cost:
                accepted_route, accepted_cost = greedy_route, greedy_cost

            qaoa_cost = None
            qaoa_runtime = 0.0
            qaoa_backend = "none"
            qaoa_depth: int | None = None
            qaoa_two_qubit_terms: int | None = None
            selected_qaoa_moves = 0
            marginal = 0.0
            qaoa_gap_to_exact: float | None = None
            q_reward = None
            qaoa_used = False
            qaoa_skipped = False
            skip_reason = ""

            gate_reason = self._gatekeeper_reason(moves, old_cost, greedy_cost, exact_cost, qaoa_calls_used)
            if gate_reason is not None:
                qaoa_skipped = True
                skip_reason = gate_reason
            else:
                try:
                    qres = self.qaoa.solve(moves, qcfg)
                    qaoa_calls_used += 1
                    qaoa_used = True
                    qaoa_runtime = qres.runtime
                    qaoa_backend = qres.backend
                    qaoa_depth = qres.circuit_depth
                    qaoa_two_qubit_terms = qres.two_qubit_terms
                    selected_qaoa_moves = len(qres.selected_indices)
                    if qres.selected_indices:
                        qaoa_route = self._apply_indices(current_route, moves, qres.selected_indices)
                        qaoa_cost = route_cost(qaoa_route, distance_matrix)
                        marginal = max(0.0, greedy_cost - qaoa_cost) / max(old_cost, 1e-12)
                        if exact_cost is not None:
                            qaoa_gap_to_exact = (qaoa_cost - exact_cost) / max(old_cost, 1e-12)
                        if qaoa_cost + self.cfg.min_route_improvement < accepted_cost:
                            accepted_route, accepted_cost = qaoa_route, qaoa_cost
                    else:
                        qaoa_cost = old_cost
                        if exact_cost is not None:
                            qaoa_gap_to_exact = (qaoa_cost - exact_cost) / max(old_cost, 1e-12)
                        note = "qaoa_selected_no_moves"
                    q_reward = marginal - 0.001 * qaoa_runtime
                    if qaoa_gap_to_exact is not None:
                        q_reward -= max(0.0, qaoa_gap_to_exact) * 0.1
                    self.config_bandit.update(qcfg, q_reward)
                except QiskitUnavailableError:
                    if self.cfg.require_qiskit:
                        raise
                    qaoa_skipped = True
                    skip_reason = "qiskit_unavailable_skipped_quantum"
                except Exception as exc:
                    note = f"qaoa_error:{type(exc).__name__}"
                    q_reward = -0.1
                    self.config_bandit.update(qcfg, q_reward)

            if accepted_cost + self.cfg.min_route_improvement < current_cost:
                current_route, current_cost = accepted_route, accepted_cost
                if current_cost + self.cfg.min_route_improvement < best_cost:
                    best_route, best_cost = list(current_route), current_cost

            op_reward = self._reward(old_cost, accepted_cost, qaoa_runtime)
            self.operator_bandit.update(operator, op_reward)
            history.append(
                LargeIterationLog(
                    iteration=it,
                    operator=operator,
                    qaoa_config=qcfg.name,
                    old_cost=old_cost,
                    greedy_cost=greedy_cost,
                    exact_cost=exact_cost,
                    qaoa_cost=qaoa_cost,
                    accepted_cost=accepted_cost,
                    qaoa_used=qaoa_used,
                    qaoa_skipped=qaoa_skipped,
                    skip_reason=skip_reason,
                    num_candidate_moves=len(moves),
                    num_positive_moves=positive_moves,
                    num_selected_greedy_moves=len(greedy_indices),
                    num_selected_exact_moves=None if exact_indices is None else len(exact_indices),
                    num_selected_qaoa_moves=selected_qaoa_moves,
                    qaoa_runtime=qaoa_runtime,
                    qaoa_backend=qaoa_backend,
                    qaoa_circuit_depth=qaoa_depth,
                    qaoa_two_qubit_terms=qaoa_two_qubit_terms,
                    marginal_qaoa_gain=marginal,
                    qaoa_gap_to_exact=qaoa_gap_to_exact,
                    operator_reward=op_reward,
                    config_reward=q_reward,
                    note=note,
                )
            )

        return LargeSearchResult(
            initial_route=initial_route,
            initial_cost=initial_cost,
            preprocessed_route=preprocessed_route,
            preprocessed_cost=preprocessed_cost,
            best_route=best_route,
            best_cost=best_cost,
            history=history,
            total_runtime=time.perf_counter() - t0,
        )
