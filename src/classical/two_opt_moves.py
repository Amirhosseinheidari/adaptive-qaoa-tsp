from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple
import itertools
import numpy as np

from src.utils.route import Route, route_cost, validate_route


@dataclass(frozen=True)
class TwoOptMove:
    """A 2-opt reversal move on a cyclic route.

    The route is represented without repeating the depot. The move cuts edges
    (route[i], route[i+1]) and (route[j], route[j+1]) and reverses the segment
    route[i+1:j+1]. We only generate moves with 0 <= i < j < n and j > i + 1.
    """

    i: int
    j: int
    gain: float
    old_edges: Tuple[Tuple[int, int], Tuple[int, int]]
    new_edges: Tuple[Tuple[int, int], Tuple[int, int]]
    operator: str = "gain"

    @property
    def interval(self) -> Tuple[int, int]:
        return (self.i + 1, self.j)

    @property
    def key(self) -> Tuple[int, int]:
        return (self.i, self.j)


def two_opt_gain(route: Sequence[int], distance_matrix: np.ndarray, i: int, j: int) -> float:
    n = len(route)
    if not (0 <= i < j < n):
        raise ValueError("indices must satisfy 0 <= i < j < n")
    if j == i + 1:
        return 0.0
    a, b = route[i], route[(i + 1) % n]
    c, d = route[j], route[(j + 1) % n]
    before = float(distance_matrix[a, b] + distance_matrix[c, d])
    after = float(distance_matrix[a, c] + distance_matrix[b, d])
    return before - after


def make_two_opt_move(route: Sequence[int], distance_matrix: np.ndarray, i: int, j: int, operator: str = "gain") -> TwoOptMove:
    n = len(route)
    a, b = route[i], route[(i + 1) % n]
    c, d = route[j], route[(j + 1) % n]
    return TwoOptMove(
        i=int(i),
        j=int(j),
        gain=float(two_opt_gain(route, distance_matrix, i, j)),
        old_edges=((int(a), int(b)), (int(c), int(d))),
        new_edges=((int(a), int(c)), (int(b), int(d))),
        operator=operator,
    )


def apply_two_opt_move(route: Sequence[int], move: TwoOptMove) -> Route:
    out = list(route)
    i, j = move.i, move.j
    out[i + 1 : j + 1] = reversed(out[i + 1 : j + 1])
    return out


def moves_conflict(a: TwoOptMove, b: TwoOptMove, min_separation: int = 1) -> bool:
    """Return True if two 2-opt intervals overlap or are too close.

    We keep the conflict rule conservative because applying multiple 2-opt
    reversals changes positions. Non-overlapping intervals with a small gap are
    safer to apply sequentially.
    """

    a1, a2 = a.interval
    b1, b2 = b.interval
    if a1 > b1:
        a1, a2, b1, b2 = b1, b2, a1, a2
    return not (a2 + min_separation < b1)


def conflict_matrix(moves: Sequence[TwoOptMove], min_separation: int = 1) -> np.ndarray:
    m = len(moves)
    mat = np.zeros((m, m), dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            mat[i, j] = mat[j, i] = moves_conflict(moves[i], moves[j], min_separation=min_separation)
    return mat


def apply_compatible_moves(route: Sequence[int], moves: Sequence[TwoOptMove]) -> Route:
    """Apply a set of non-conflicting 2-opt moves from right to left.

    Applying from larger indices to smaller indices preserves earlier interval
    positions for non-overlapping intervals.
    """

    out = list(route)
    selected = sorted(moves, key=lambda mv: mv.i, reverse=True)
    for mv in selected:
        out = apply_two_opt_move(out, mv)
    return out


def _all_valid_pairs(n: int) -> Iterable[Tuple[int, int]]:
    for i in range(n - 2):
        for j in range(i + 2, n):
            # avoid reversing the whole cycle by cutting (0,1) and (n-1,0)
            if i == 0 and j == n - 1:
                continue
            yield i, j


def generate_two_opt_candidates(
    route: Sequence[int],
    distance_matrix: np.ndarray,
    max_candidates: int = 12,
    operator: str = "gain",
    rng: np.random.Generator | None = None,
    sample_pool: int | None = None,
) -> List[TwoOptMove]:
    """Generate candidate 2-opt moves for a large TSP route.

    operator:
      - gain: highest positive 2-opt gains.
      - long_edge: moves touching long edges.
      - random: random valid moves, useful for exploration.
      - hybrid: score combines gain and old-edge length.
    """

    n = len(route)
    rng = rng or np.random.default_rng()
    pairs = list(_all_valid_pairs(n))
    if sample_pool is not None and sample_pool > 0 and len(pairs) > sample_pool:
        idx = rng.choice(len(pairs), size=sample_pool, replace=False)
        pairs = [pairs[int(k)] for k in idx]

    edge_len = np.array([distance_matrix[route[i], route[(i + 1) % n]] for i in range(n)], dtype=float)
    edge_scale = float(np.max(edge_len) - np.min(edge_len) + 1e-12)
    gain_values = []
    moves: List[TwoOptMove] = []
    for i, j in pairs:
        mv = make_two_opt_move(route, distance_matrix, i, j, operator=operator)
        moves.append(mv)
        gain_values.append(mv.gain)
    if not moves:
        return []

    gains = np.array(gain_values, dtype=float)
    gain_scale = float(np.max(gains) - np.min(gains) + 1e-12)

    def score(mv: TwoOptMove) -> float:
        if operator == "random":
            return float(rng.random())
        old_len = sum(distance_matrix[a, b] for a, b in mv.old_edges)
        old_norm = (old_len - 2.0 * float(np.min(edge_len))) / max(2.0 * edge_scale, 1e-12)
        gain_norm = (mv.gain - float(np.min(gains))) / gain_scale
        if operator == "long_edge":
            return 0.60 * float(old_norm) + 0.40 * max(0.0, float(mv.gain))
        if operator == "hybrid":
            return 0.55 * float(gain_norm) + 0.45 * float(old_norm)
        # default: gain
        return float(mv.gain)

    ranked = sorted(moves, key=score, reverse=True)
    # keep a few non-positive moves only for exploration; usually they are not useful
    useful = [m for m in ranked if m.gain > 1e-12]
    if len(useful) >= max_candidates:
        return useful[:max_candidates]
    return ranked[:max_candidates]


def greedy_compatible_selection(moves: Sequence[TwoOptMove], conflict_penalty: float = 1e9) -> List[int]:
    selected: List[int] = []
    for idx, mv in sorted(enumerate(moves), key=lambda x: x[1].gain, reverse=True):
        if mv.gain <= 0:
            continue
        if all(not moves_conflict(mv, moves[j]) for j in selected):
            selected.append(idx)
    return selected


def exact_move_subset_selection(moves: Sequence[TwoOptMove], penalty: float | None = None, max_enumeration_qubits: int = 20) -> List[int]:
    """Exact classical selection for evaluation only.

    It maximizes sum(gain) - penalty * conflicts. Do not use this as the main
    method for large candidate sets; it is included to measure QAOA quality.
    """

    m = len(moves)
    if m > max_enumeration_qubits:
        raise ValueError(f"exact enumeration over {m} moves is disabled; max={max_enumeration_qubits}")
    if penalty is None:
        penalty = max(1.0, sum(max(0.0, mv.gain) for mv in moves) + 1.0)
    conflicts = conflict_matrix(moves)
    best_score = -float("inf")
    best_subset: List[int] = []
    for mask in range(1 << m):
        subset = [i for i in range(m) if (mask >> i) & 1]
        gain = sum(moves[i].gain for i in subset)
        conf = 0
        for a, b in itertools.combinations(subset, 2):
            if conflicts[a, b]:
                conf += 1
        score = gain - penalty * conf
        if score > best_score:
            best_score = score
            best_subset = subset
    return best_subset
