from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Hashable, List, Sequence, TypeVar
import math
import random

A = TypeVar("A", bound=Hashable)


@dataclass
class BanditSnapshot:
    arm: Hashable
    count: float
    value: float


class DiscountedUCB(Generic[A]):
    """Discounted UCB for non-stationary adaptive operator/config selection."""

    def __init__(self, arms: Sequence[A], exploration_c: float = 1.15, rho: float = 0.25, seed: int | None = None):
        if not arms:
            raise ValueError("arms must not be empty")
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        self.arms: List[A] = list(arms)
        self.c = float(exploration_c)
        self.rho = float(rho)
        self.counts = {arm: 0.0 for arm in self.arms}
        self.values = {arm: 0.0 for arm in self.arms}
        self.total_steps = 0.0
        self._random = random.Random(seed)

    def select_arm(self) -> A:
        self.total_steps += 1.0
        unexplored = [arm for arm in self.arms if self.counts[arm] <= 0.0]
        if unexplored:
            return self._random.choice(unexplored)

        total = max(1.0, sum(self.counts.values()))
        scores = {}
        for arm in self.arms:
            exploit = self.values[arm]
            explore = self.c * math.sqrt(math.log(total + 1.0) / (self.counts[arm] + 1e-9))
            scores[arm] = exploit + explore
        return max(scores, key=scores.get)

    def update(self, arm: A, reward: float) -> None:
        if arm not in self.values:
            raise KeyError(f"Unknown arm: {arm}")
        # Discount all arms to adapt to non-stationarity.
        for a in self.arms:
            self.counts[a] *= (1.0 - self.rho * 0.15)
            self.values[a] *= (1.0 - self.rho * 0.05)
        self.counts[arm] += 1.0
        self.values[arm] = (1.0 - self.rho) * self.values[arm] + self.rho * float(reward)

    def snapshot(self) -> List[BanditSnapshot]:
        return [BanditSnapshot(arm=a, count=self.counts[a], value=self.values[a]) for a in self.arms]
