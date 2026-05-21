from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from src.utils.route import Segment, city_contributions, edge_lengths


@dataclass
class CandidateNeighborhood:
    segment: Segment
    operator: str
    score: float
    reason: str


def _window_start(center: int, k: int, n: int) -> int:
    return int((center - k // 2) % n)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mn = float(np.min(values))
    mx = float(np.max(values))
    if mx - mn < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - mn) / (mx - mn)


def long_edge_candidates(route: Sequence[int], distance_matrix: np.ndarray, k: int, top_m: int = 8) -> List[CandidateNeighborhood]:
    n = len(route)
    lengths = edge_lengths(route, distance_matrix)
    norm = _normalize(lengths)
    order = np.argsort(-lengths)[:top_m]
    out: List[CandidateNeighborhood] = []
    for edge_idx in order:
        # Put the long edge roughly inside the repair window.
        start = _window_start(int(edge_idx), k, n)
        score = float(norm[edge_idx])
        out.append(CandidateNeighborhood(Segment(start=start, k=k), "long_edge", score, "window around long edge"))
    return out


def high_contribution_candidates(route: Sequence[int], distance_matrix: np.ndarray, k: int, top_m: int = 8) -> List[CandidateNeighborhood]:
    n = len(route)
    contrib = city_contributions(route, distance_matrix)
    norm = _normalize(contrib)
    order = np.argsort(-contrib)[:top_m]
    out: List[CandidateNeighborhood] = []
    for idx in order:
        start = _window_start(int(idx), k, n)
        score = float(norm[idx])
        out.append(CandidateNeighborhood(Segment(start=start, k=k), "high_contribution", score, "window around high-contribution city"))
    return out


def regret_candidates(route: Sequence[int], distance_matrix: np.ndarray, k: int, top_m: int = 8) -> List[CandidateNeighborhood]:
    """Regret score: how bad the current predecessor/successor pair is relative to nearest alternatives."""
    n = len(route)
    regret = np.zeros(n, dtype=float)
    for pos, city in enumerate(route):
        prev_city = route[(pos - 1) % n]
        next_city = route[(pos + 1) % n]
        current = distance_matrix[prev_city, city] + distance_matrix[city, next_city]
        nearest_two = np.partition(distance_matrix[city] + np.eye(n)[city] * 1e9, 1)[:2]
        regret[pos] = current - float(np.sum(nearest_two))
    norm = _normalize(regret)
    order = np.argsort(-regret)[:top_m]
    out: List[CandidateNeighborhood] = []
    for idx in order:
        start = _window_start(int(idx), k, n)
        score = float(norm[idx])
        out.append(CandidateNeighborhood(Segment(start=start, k=k), "regret", score, "window around high-regret city"))
    return out


def stagnation_candidates(
    route: Sequence[int],
    distance_matrix: np.ndarray,
    k: int,
    stagnation_memory: Dict[Tuple[int, int], int] | None = None,
    top_m: int = 8,
) -> List[CandidateNeighborhood]:
    n = len(route)
    stagnation_memory = stagnation_memory or {}
    all_windows = [Segment(start=i, k=k) for i in range(n)]
    scored = []
    for seg in all_windows:
        age = stagnation_memory.get(seg.key(n), 0)
        scored.append((age, seg))
    scored.sort(reverse=True, key=lambda x: x[0])
    max_age = max([a for a, _ in scored] + [1])
    out: List[CandidateNeighborhood] = []
    for age, seg in scored[:top_m]:
        score = float(age / max_age) if max_age > 0 else 0.0
        out.append(CandidateNeighborhood(seg, "stagnation", score, "old or repeatedly unproductive window"))
    return out


def random_candidates(route: Sequence[int], distance_matrix: np.ndarray, k: int, top_m: int = 8, rng: np.random.Generator | None = None) -> List[CandidateNeighborhood]:
    n = len(route)
    rng = rng or np.random.default_rng()
    starts = rng.choice(n, size=min(top_m, n), replace=False)
    return [CandidateNeighborhood(Segment(start=int(s), k=k), "random", 0.25, "random exploration window") for s in starts]


def generate_candidates(
    operator: str,
    route: Sequence[int],
    distance_matrix: np.ndarray,
    k: int,
    top_m: int = 8,
    rng: np.random.Generator | None = None,
    stagnation_memory: Dict[Tuple[int, int], int] | None = None,
) -> List[CandidateNeighborhood]:
    if k < 2 or k >= len(route):
        raise ValueError("k must be at least 2 and smaller than route length")
    if operator == "long_edge":
        return long_edge_candidates(route, distance_matrix, k, top_m)
    if operator == "high_contribution":
        return high_contribution_candidates(route, distance_matrix, k, top_m)
    if operator == "regret":
        return regret_candidates(route, distance_matrix, k, top_m)
    if operator == "stagnation":
        return stagnation_candidates(route, distance_matrix, k, stagnation_memory, top_m)
    if operator == "random":
        return random_candidates(route, distance_matrix, k, top_m, rng)
    raise ValueError(f"Unknown neighborhood operator: {operator}")
