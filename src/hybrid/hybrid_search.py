from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple
import time
import numpy as np

from src.adaptive.discounted_ucb import DiscountedUCB
from src.adaptive.gatekeeper import QAOAGatekeeper
from src.adaptive.reward import operator_reward, qaoa_marginal_reward
from src.classical.nearest_neighbor import nearest_neighbor_route
from src.classical.two_opt import two_opt
from src.classical.local_repair import cheap_classical_repair
from src.neighborhoods.operators import CandidateNeighborhood, generate_candidates
from src.quantum.permutation_qaoa import PermutationQAOASolver, QAOAConfig
from src.utils.route import (
    Segment,
    replace_segment,
    route_cost,
    segment_boundaries,
    segment_nodes,
    validate_route,
)


@dataclass
class SearchConfig:
    max_iterations: int = 40
    exploration_c: float = 1.15
    discount_rho: float = 0.25
    qaoa_budget: int = 18
    max_recent_memory: int = 12
    candidate_pool_size: int = 8
    min_neighborhood_score: float = 0.05
    classical_strong_improvement: float = 0.008
    min_predicted_gain: float = 0.0001
    seed: int | None = 42


@dataclass
class IterationLog:
    iteration: int
    operator: str
    qaoa_config: str
    segment_start: int
    segment_k: int
    old_cost: float
    classical_cost: float
    qaoa_cost: float | None
    accepted_cost: float
    used_qaoa: bool
    qaoa_valid: bool
    qaoa_runtime: float
    gatekeeper_reason: str
    marginal_gain: float
    operator_reward: float
    config_reward: float | None


@dataclass
class SearchResult:
    initial_route: List[int]
    initial_cost: float
    preprocessed_route: List[int]
    preprocessed_cost: float
    best_route: List[int]
    best_cost: float
    history: List[IterationLog]
    qaoa_calls: int
    qaoa_valid_calls: int
    wasted_qaoa_calls: int
    total_runtime: float

    def summary(self) -> Dict[str, float | int]:
        marginal = [h.marginal_gain for h in self.history if h.used_qaoa]
        return {
            "initial_cost": self.initial_cost,
            "preprocessed_cost": self.preprocessed_cost,
            "best_cost": self.best_cost,
            "improvement_over_initial_pct": 100.0 * (self.initial_cost - self.best_cost) / max(self.initial_cost, 1e-12),
            "improvement_over_preprocessed_pct": 100.0 * (self.preprocessed_cost - self.best_cost) / max(self.preprocessed_cost, 1e-12),
            "qaoa_calls": self.qaoa_calls,
            "qaoa_valid_calls": self.qaoa_valid_calls,
            "qaoa_validity_rate": self.qaoa_valid_calls / max(self.qaoa_calls, 1),
            "wasted_qaoa_calls": self.wasted_qaoa_calls,
            "mean_marginal_qaoa_gain": float(np.mean(marginal)) if marginal else 0.0,
            "total_runtime": self.total_runtime,
        }


class AdaptiveHybridQAOASearch:
    def __init__(
        self,
        operators: Sequence[str],
        qaoa_configs: Sequence[QAOAConfig],
        search_config: SearchConfig | None = None,
    ):
        if not operators:
            raise ValueError("operators must not be empty")
        if not qaoa_configs:
            raise ValueError("qaoa_configs must not be empty")
        self.operators = list(operators)
        self.qaoa_configs = list(qaoa_configs)
        self.cfg = search_config or SearchConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.operator_bandit = DiscountedUCB(
            self.operators,
            exploration_c=self.cfg.exploration_c,
            rho=self.cfg.discount_rho,
            seed=self.cfg.seed,
        )
        self.config_bandit = DiscountedUCB(
            self.qaoa_configs,
            exploration_c=self.cfg.exploration_c,
            rho=self.cfg.discount_rho,
            seed=None if self.cfg.seed is None else self.cfg.seed + 7,
        )
        self.gatekeeper = QAOAGatekeeper(
            max_qaoa_budget=self.cfg.qaoa_budget,
            max_segment_size=max(c.k for c in self.qaoa_configs),
            min_neighborhood_score=self.cfg.min_neighborhood_score,
            classical_strong_improvement=self.cfg.classical_strong_improvement,
            min_predicted_gain=self.cfg.min_predicted_gain,
        )
        self.qaoa_solver = PermutationQAOASolver(seed=None if self.cfg.seed is None else self.cfg.seed + 17)
        self.stagnation_memory: Dict[Tuple[int, int], int] = {}
        self.recent_segments: List[Tuple[int, int]] = []

    def _select_candidate(self, candidates: List[CandidateNeighborhood], n: int) -> CandidateNeighborhood:
        if not candidates:
            raise ValueError("no candidate neighborhoods generated")
        # Penalize recently tested segments but do not make them impossible.
        scored = []
        recent = set(self.recent_segments)
        for cand in candidates:
            key = cand.segment.key(n)
            penalty = 0.20 if key in recent else 0.0
            scored.append((cand.score - penalty, cand))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def _remember_segment(self, segment: Segment, n: int, improved: bool) -> None:
        key = segment.key(n)
        self.recent_segments.append(key)
        if len(self.recent_segments) > self.cfg.max_recent_memory:
            self.recent_segments.pop(0)
        for old_key in list(self.stagnation_memory.keys()):
            self.stagnation_memory[old_key] += 1
        self.stagnation_memory[key] = 0 if improved else self.stagnation_memory.get(key, 0) + 1

    def run(self, distance_matrix: np.ndarray, initial_route: Sequence[int] | None = None, two_opt_max_passes: int = 20) -> SearchResult:
        t0 = time.perf_counter()
        n = distance_matrix.shape[0]
        if initial_route is None:
            initial_route = nearest_neighbor_route(distance_matrix, start=0)
        initial_route = list(initial_route)
        if not validate_route(initial_route, n):
            raise ValueError("invalid initial route")
        initial_cost = route_cost(initial_route, distance_matrix)

        current_route, current_cost, _ = two_opt(initial_route, distance_matrix, max_passes=two_opt_max_passes)
        preprocessed_route = list(current_route)
        preprocessed_cost = current_cost
        best_route = list(current_route)
        best_cost = current_cost

        history: List[IterationLog] = []
        qaoa_calls = 0
        qaoa_valid_calls = 0
        wasted_qaoa_calls = 0

        for it in range(1, self.cfg.max_iterations + 1):
            iter_start = time.perf_counter()
            operator = self.operator_bandit.select_arm()
            qcfg = self.config_bandit.select_arm()

            k = min(qcfg.k, n - 1)
            candidates = generate_candidates(
                operator=operator,
                route=current_route,
                distance_matrix=distance_matrix,
                k=k,
                top_m=self.cfg.candidate_pool_size,
                rng=self.rng,
                stagnation_memory=self.stagnation_memory,
            )
            cand = self._select_candidate(candidates, n)
            segment = cand.segment
            old_cost = current_cost

            classical_route, classical_cost, classical_improved = cheap_classical_repair(current_route, segment, distance_matrix)
            classical_improvement_ratio = max(0.0, old_cost - classical_cost) / max(old_cost, 1e-12)
            predicted_gain = cand.score * 0.01
            recently_tested = segment.key(n) in set(self.recent_segments)
            decision = self.gatekeeper.decide(
                segment_size=segment.k,
                neighborhood_score=cand.score,
                qaoa_budget_used=qaoa_calls,
                classical_improvement_ratio=classical_improvement_ratio,
                predicted_gain=predicted_gain,
                recently_tested=recently_tested,
            )

            used_qaoa = False
            qaoa_valid = False
            qaoa_runtime = 0.0
            qaoa_cost = None
            q_reward = None
            marginal_gain = 0.0
            accepted_route = list(current_route)
            accepted_cost = current_cost

            # Cheap classical repair can be accepted even if QAOA is skipped.
            if classical_cost + 1e-12 < accepted_cost:
                accepted_route = classical_route
                accepted_cost = classical_cost

            if decision.use_qaoa:
                used_qaoa = True
                qaoa_calls += 1
                nodes = segment_nodes(current_route, segment)
                left, right = segment_boundaries(current_route, segment)
                qres = self.qaoa_solver.solve(nodes, left, right, distance_matrix, qcfg)
                qaoa_valid = bool(qres.valid)
                qaoa_runtime = qres.runtime
                if qaoa_valid:
                    qaoa_valid_calls += 1
                    qaoa_route = replace_segment(current_route, segment, qres.best_order)
                    qaoa_cost = route_cost(qaoa_route, distance_matrix)
                    marginal_gain = max(0.0, classical_cost - qaoa_cost) / max(old_cost, 1e-12)
                    if qaoa_cost + 1e-12 < accepted_cost:
                        accepted_route = qaoa_route
                        accepted_cost = qaoa_cost
                    else:
                        wasted_qaoa_calls += 1
                else:
                    wasted_qaoa_calls += 1
                    qaoa_cost = None
                q_reward = qaoa_marginal_reward(
                    old_cost=old_cost,
                    classical_cost=classical_cost,
                    qaoa_cost=qaoa_cost if qaoa_cost is not None else old_cost,
                    runtime=qaoa_runtime,
                    is_valid=qaoa_valid,
                )
                self.config_bandit.update(qcfg, q_reward)

            improved = accepted_cost + 1e-12 < current_cost
            if improved:
                current_route = accepted_route
                current_cost = accepted_cost
                if current_cost + 1e-12 < best_cost:
                    best_route = list(current_route)
                    best_cost = current_cost

            op_reward = operator_reward(old_cost, accepted_cost, time.perf_counter() - iter_start)
            self.operator_bandit.update(operator, op_reward)
            self._remember_segment(segment, n, improved)

            history.append(
                IterationLog(
                    iteration=it,
                    operator=operator,
                    qaoa_config=qcfg.name,
                    segment_start=segment.start,
                    segment_k=segment.k,
                    old_cost=old_cost,
                    classical_cost=classical_cost,
                    qaoa_cost=qaoa_cost,
                    accepted_cost=accepted_cost,
                    used_qaoa=used_qaoa,
                    qaoa_valid=qaoa_valid,
                    qaoa_runtime=qaoa_runtime,
                    gatekeeper_reason=decision.reason,
                    marginal_gain=marginal_gain,
                    operator_reward=op_reward,
                    config_reward=q_reward,
                )
            )

        total_runtime = time.perf_counter() - t0
        return SearchResult(
            initial_route=initial_route,
            initial_cost=initial_cost,
            preprocessed_route=preprocessed_route,
            preprocessed_cost=preprocessed_cost,
            best_route=best_route,
            best_cost=best_cost,
            history=history,
            qaoa_calls=qaoa_calls,
            qaoa_valid_calls=qaoa_valid_calls,
            wasted_qaoa_calls=wasted_qaoa_calls,
            total_runtime=total_runtime,
        )
