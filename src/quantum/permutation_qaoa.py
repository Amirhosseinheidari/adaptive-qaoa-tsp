from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import List, Sequence, Tuple
import time
import numpy as np

from src.utils.route import segment_path_cost


@dataclass(frozen=True)
class QAOAConfig:
    name: str
    p: int = 1
    shots: int = 512
    maxiter: int = 40
    k: int = 4


@dataclass
class QAOAResult:
    best_order: List[int]
    best_cost: float
    valid: bool
    runtime: float
    expected_cost: float
    probability_best: float
    sampled_best_count: int
    params: List[float]


class PermutationQAOASolver:
    """Feasible-subspace QAOA-style solver for local TSP permutation repair.

    Basis states are all permutations of the selected segment cities. The cost Hamiltonian is
    diagonal. The mixer is a product of adjacent-swap rotations, which keeps the state inside
    the feasible permutation subspace. This avoids invalid one-hot bitstrings for local repair.
    """

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _all_permutations(nodes: Sequence[int]) -> List[Tuple[int, ...]]:
        return list(permutations([int(x) for x in nodes]))

    @staticmethod
    def _costs(perms: Sequence[Tuple[int, ...]], left: int, right: int, distance_matrix: np.ndarray) -> np.ndarray:
        return np.array([segment_path_cost(left, p, right, distance_matrix) for p in perms], dtype=float)

    @staticmethod
    def _swap_partner_indices(perms: Sequence[Tuple[int, ...]], k: int) -> List[List[Tuple[int, int]]]:
        index = {p: i for i, p in enumerate(perms)}
        pairs_by_pos: List[List[Tuple[int, int]]] = []
        for pos in range(k - 1):
            seen = set()
            pairs = []
            for i, p in enumerate(perms):
                q = list(p)
                q[pos], q[pos + 1] = q[pos + 1], q[pos]
                j = index[tuple(q)]
                key = tuple(sorted((i, j)))
                if key not in seen:
                    seen.add(key)
                    pairs.append((key[0], key[1]))
            pairs_by_pos.append(pairs)
        return pairs_by_pos

    @staticmethod
    def _normalize_costs(costs: np.ndarray) -> np.ndarray:
        mn = float(np.min(costs))
        mx = float(np.max(costs))
        if mx - mn < 1e-12:
            return np.zeros_like(costs)
        return (costs - mn) / (mx - mn)

    def _apply_phase(self, state: np.ndarray, normalized_costs: np.ndarray, gamma: float) -> np.ndarray:
        return state * np.exp(-1j * gamma * normalized_costs)

    def _apply_swap_mixer(self, state: np.ndarray, pairs_by_pos: List[List[Tuple[int, int]]], beta: float) -> np.ndarray:
        out = state.copy()
        c = np.cos(beta)
        s = np.sin(beta)
        for pairs in pairs_by_pos:
            new_state = out.copy()
            for i, j in pairs:
                ai = out[i]
                aj = out[j]
                new_state[i] = c * ai - 1j * s * aj
                new_state[j] = c * aj - 1j * s * ai
            out = new_state
        norm = np.linalg.norm(out)
        if norm > 0:
            out = out / norm
        return out

    def _state_for_params(
        self,
        params: Sequence[float],
        p: int,
        normalized_costs: np.ndarray,
        pairs_by_pos: List[List[Tuple[int, int]]],
    ) -> np.ndarray:
        m = len(normalized_costs)
        state = np.ones(m, dtype=complex) / np.sqrt(m)
        gammas = params[:p]
        betas = params[p:]
        for layer in range(p):
            state = self._apply_phase(state, normalized_costs, gammas[layer])
            state = self._apply_swap_mixer(state, pairs_by_pos, betas[layer])
        return state

    def _objective(self, params: Sequence[float], p: int, normalized_costs: np.ndarray, pairs_by_pos: List[List[Tuple[int, int]]]) -> float:
        state = self._state_for_params(params, p, normalized_costs, pairs_by_pos)
        probs = np.abs(state) ** 2
        return float(np.dot(probs, normalized_costs))

    def _random_search_params(self, p: int, normalized_costs: np.ndarray, pairs_by_pos: List[List[Tuple[int, int]]], maxiter: int) -> List[float]:
        best_params = None
        best_obj = float("inf")
        # Include a few sensible deterministic candidates.
        candidates = []
        for gamma in [0.2, 0.6, 1.0, 1.6, 2.2]:
            for beta in [0.1, 0.25, 0.45, 0.7]:
                candidates.append([gamma] * p + [beta] * p)
        while len(candidates) < maxiter:
            gammas = self.rng.uniform(0.0, 2.5, size=p).tolist()
            betas = self.rng.uniform(0.0, 0.9, size=p).tolist()
            candidates.append(gammas + betas)
        for cand in candidates[:maxiter]:
            obj = self._objective(cand, p, normalized_costs, pairs_by_pos)
            if obj < best_obj:
                best_obj = obj
                best_params = list(cand)
        assert best_params is not None
        return best_params

    def solve(
        self,
        nodes: Sequence[int],
        left: int,
        right: int,
        distance_matrix: np.ndarray,
        config: QAOAConfig,
    ) -> QAOAResult:
        start_time = time.perf_counter()
        nodes = [int(x) for x in nodes]
        k = len(nodes)
        if k < 2:
            raise ValueError("local QAOA needs at least two internal nodes")
        if k > 7:
            raise ValueError("permutation-space QAOA is intended for k <= 7")

        perms = self._all_permutations(nodes)
        costs = self._costs(perms, int(left), int(right), distance_matrix)
        norm_costs = self._normalize_costs(costs)
        pairs_by_pos = self._swap_partner_indices(perms, k)
        p = max(1, int(config.p))

        params = self._random_search_params(p, norm_costs, pairs_by_pos, max(1, int(config.maxiter)))
        state = self._state_for_params(params, p, norm_costs, pairs_by_pos)
        probs = np.abs(state) ** 2
        probs = probs / np.sum(probs)
        expected = float(np.dot(probs, costs))

        shots = max(1, int(config.shots))
        sampled_idx = self.rng.choice(len(perms), size=shots, replace=True, p=probs)
        unique, counts = np.unique(sampled_idx, return_counts=True)
        best_sampled_idx = int(unique[np.argmin(costs[unique])])
        best_order = list(perms[best_sampled_idx])
        best_cost = float(costs[best_sampled_idx])
        sampled_best_count = int(counts[np.where(unique == best_sampled_idx)][0])
        runtime = time.perf_counter() - start_time
        return QAOAResult(
            best_order=best_order,
            best_cost=best_cost,
            valid=(set(best_order) == set(nodes) and len(best_order) == len(nodes)),
            runtime=runtime,
            expected_cost=expected,
            probability_best=float(probs[best_sampled_idx]),
            sampled_best_count=sampled_best_count,
            params=[float(x) for x in params],
        )
