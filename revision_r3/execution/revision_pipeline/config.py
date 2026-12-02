from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class HawkesConfig:
    mu: float = 0.01
    beta: float = 0.60
    eta: float = 0.35
    horizon_min: float = 540.0
    @property
    def alpha_jump(self) -> float: return float(self.eta*self.beta)
    def validate(self):
        if self.mu < 0 or self.beta <= 0 or not (0 <= self.eta < 1) or self.horizon_min <= 0:
            raise ValueError("Invalid Hawkes parameters")

@dataclass(frozen=True)
class CouplingConfig:
    kappa: float = 0.90
    clip_min: float = 0.50
    clip_max: float = 3.00

@dataclass(frozen=True)
class ScenarioConfig:
    method: str = "pert"
    pert_lambda: float = 4.0

@dataclass(frozen=True)
class ObjectiveConfig:
    risk_mode: str = "cvar"
    alpha: float = 0.95
    lambda_distance: float = 1.0
    lambda_tardiness: float = 2.0
    lambda_over_weight: float = 10.0
    lambda_over_volume: float = 10.0
    def validate(self):
        if self.risk_mode not in {"mean","cvar"}: raise ValueError("risk_mode")
        if not 0 < self.alpha < 1: raise ValueError("alpha")

@dataclass(frozen=True)
class ScalingConfig:
    time_units_per_minute: int = 60      # seconds
    distance_units_per_km: int = 1000    # metres
    weight_units_per_kg: int = 1000      # grams
    volume_units_per_m3: int = 1_000_000 # cm^3

@dataclass(frozen=True)
class ALNSConfig:
    iterations: int = 30
    q_remove: int = 4
    reaction: float = 0.20
    segment_length: int = 10
    score_global_best: float = 8.0
    score_improvement: float = 4.0
    score_accepted: float = 1.0
    initial_temperature: float = 5.0
    cooling: float = 0.99

@dataclass(frozen=True)
class RLConfig:
    policy_type: str = "ff"
    episodes: int = 3
    steps_per_episode: int = 3
    q_remove: int = 3
    hidden_dim: int = 32
    learning_rate: float = 1e-3
    gamma: float = 0.99
    train_batch_scenarios: int = 3
