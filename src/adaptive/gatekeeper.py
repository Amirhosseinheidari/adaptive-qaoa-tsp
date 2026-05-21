from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GatekeeperDecision:
    use_qaoa: bool
    reason: str


@dataclass
class QAOAGatekeeper:
    max_qaoa_budget: int = 20
    max_segment_size: int = 5
    min_neighborhood_score: float = 0.05
    classical_strong_improvement: float = 0.008
    min_predicted_gain: float = 0.0001

    def decide(
        self,
        segment_size: int,
        neighborhood_score: float,
        qaoa_budget_used: int,
        classical_improvement_ratio: float,
        predicted_gain: float,
        recently_tested: bool = False,
    ) -> GatekeeperDecision:
        if qaoa_budget_used >= self.max_qaoa_budget:
            return GatekeeperDecision(False, "qaoa budget exhausted")
        if segment_size > self.max_segment_size:
            return GatekeeperDecision(False, "segment too large")
        if neighborhood_score < self.min_neighborhood_score:
            return GatekeeperDecision(False, "neighborhood score too low")
        if classical_improvement_ratio >= self.classical_strong_improvement:
            return GatekeeperDecision(False, "cheap classical repair already strong")
        if predicted_gain < self.min_predicted_gain:
            return GatekeeperDecision(False, "predicted gain too low")
        if recently_tested:
            return GatekeeperDecision(False, "neighborhood recently tested")
        return GatekeeperDecision(True, "accepted by gatekeeper")
