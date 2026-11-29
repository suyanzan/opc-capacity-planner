"""Scenario configuration.

All numbers are SYNTHETIC. They are chosen to produce a realistic-looking
problem shape (tight deadlines, ~90% load, a minority of hot lots), not to
reflect any real fab. Replace them with your own figures before drawing any
business conclusion.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NodeProfile:
    """How tape-outs of one technology node behave."""

    name: str
    arrivals_per_day: float          # Poisson mean of new tape-outs per day
    layers: tuple[int, int]          # min/max number of OPC layers per T/O
    cpu_hours_per_layer: float       # base CPU-hours per layer for a 100 mm^2 die
    max_parallel_cpus: int           # how many CPUs (licenses) one job can use at once
    turnaround_h: float              # normal due time after arrival (hours)
    hot_turnaround_h: float          # due time for hot (rush) lots (hours)


@dataclass(frozen=True)
class ScenarioConfig:
    nodes: tuple[NodeProfile, ...] = (
        NodeProfile("L28", arrivals_per_day=5.0, layers=(28, 40),
                    cpu_hours_per_layer=200.0, max_parallel_cpus=800,
                    turnaround_h=48.0, hot_turnaround_h=24.0),
        NodeProfile("L22", arrivals_per_day=3.0, layers=(32, 48),
                    cpu_hours_per_layer=260.0, max_parallel_cpus=1000,
                    turnaround_h=72.0, hot_turnaround_h=30.0),
    )
    hot_fraction: float = 0.15       # share of T/Os that are hot lots
    hot_weight: float = 3.0          # importance of a hot lot vs. a normal one
    work_noise_sigma: float = 0.18   # irreducible lognormal noise on true CPU-hours
    arrival_hours: tuple[int, int] = (8, 20)   # T/Os arrive during working hours
    days: int = 30                   # length of the arrival window
    licenses: int = 3800             # license pool = CPUs that can run OPC at once
    max_drain_days: int = 10         # extra days to let the queue finish

    # Synthetic cost model for the capacity decision (replace with real numbers)
    license_cost_per_day: float = 1.0     # cost of one license for one day
    late_penalty: float = 1500.0          # cost of one late normal T/O (hot = x hot_weight)
    lateness_penalty_per_h: float = 30.0  # extra cost per hour late (hot = x hot_weight), so a T/O
                                          # that is 10 days late costs more than one 2 hours late

    def with_(self, **kw) -> "ScenarioConfig":
        from dataclasses import replace
        return replace(self, **kw)


DEFAULT = ScenarioConfig()


@dataclass
class PredictionNoise:
    """Optional extra error injected on top of the runtime model, for robustness tests.

    mode="model": schedulers see the trained model's P50 prediction.
    mode="uniform": schedulers see true_work * (1 + U(-level, +level)).
    mode="oracle": schedulers see the true work (upper bound on what prediction can give).
    """

    mode: str = "model"
    level: float = 0.0
    extra: dict = field(default_factory=dict)
