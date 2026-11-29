"""Synthetic tape-out (T/O) demand generator.

Each new T/O becomes one OPC job. A job's true CPU-hour demand depends on
observable design features (node, layer count, die area, pattern density,
OPC recipe) plus irreducible noise, so a runtime model can learn most of it
but never all of it -- just like the real thing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEFAULT, NodeProfile, ScenarioConfig

RECIPES = ("standard", "advanced")
ADVANCED_SHARE = 0.3
ADVANCED_FACTOR = 1.6


@dataclass
class Job:
    job_id: int
    node: str
    arrival_h: float
    deadline_h: float
    hot: bool
    weight: float
    max_cpus: int
    true_work: float                 # CPU-hours the job really needs (hidden from schedulers)
    features: dict = field(default_factory=dict)
    pred_work: float = 0.0           # what schedulers believe (set by a predictor)
    pred_p90: float = 0.0
    # mutable simulation state
    done_work: float = 0.0
    finish_h: float | None = None

    @property
    def finished(self) -> bool:
        return self.finish_h is not None

    def believed_remaining(self) -> float:
        """Remaining work as a scheduler sees it (it never sees true_work).

        If the job has already run past its prediction, the scheduler assumes
        a small tail (10% of the prediction) is still left.
        """
        rem = self.pred_work - self.done_work
        return max(rem, 0.1 * self.pred_work)

    def true_remaining(self) -> float:
        return max(self.true_work - self.done_work, 0.0)


def _design_features(rng: np.random.Generator, node: NodeProfile) -> dict:
    return {
        "node": node.name,
        "layers": int(rng.integers(node.layers[0], node.layers[1] + 1)),
        "die_area_mm2": float(np.clip(rng.lognormal(np.log(90.0), 0.55), 10.0, 600.0)),
        "pattern_density": float(rng.uniform(0.3, 0.8)),
        "recipe": RECIPES[int(rng.random() < ADVANCED_SHARE)],
    }


def expected_work(features: dict, cfg: ScenarioConfig = DEFAULT) -> float:
    """Noise-free CPU-hours implied by the design features (the 'physics')."""
    node = next(n for n in cfg.nodes if n.name == features["node"])
    area_factor = (features["die_area_mm2"] / 100.0) ** 0.85
    density_factor = (0.6 + features["pattern_density"]) / 1.15
    recipe_factor = ADVANCED_FACTOR if features["recipe"] == "advanced" else 1.0
    return features["layers"] * node.cpu_hours_per_layer * area_factor * density_factor * recipe_factor


def sample_true_work(rng: np.random.Generator, features: dict, cfg: ScenarioConfig = DEFAULT) -> float:
    sigma = cfg.work_noise_sigma
    # mean-one lognormal noise
    noise = rng.lognormal(-0.5 * sigma ** 2, sigma)
    return float(expected_work(features, cfg) * noise)


def generate_jobs(seed: int, cfg: ScenarioConfig = DEFAULT,
                  rate_multiplier: np.ndarray | None = None,
                  start_id: int = 0, start_day: int = 0) -> list[Job]:
    """Generate the tape-outs arriving over cfg.days days.

    rate_multiplier: optional array of length cfg.days that scales the arrival
    rate per day (e.g. a demand surge in week 3 for 30-day look-ahead studies).
    """
    rng = np.random.default_rng(seed)
    jobs: list[Job] = []
    jid = start_id
    h0, h1 = cfg.arrival_hours
    for day in range(cfg.days):
        mult = 1.0 if rate_multiplier is None else float(rate_multiplier[day])
        for node in cfg.nodes:
            n = rng.poisson(node.arrivals_per_day * mult)
            for _ in range(n):
                feats = _design_features(rng, node)
                hot = bool(rng.random() < cfg.hot_fraction)
                arrival = (start_day + day) * 24.0 + rng.uniform(h0, h1)
                arrival = float(np.floor(arrival))  # arrivals land on hour boundaries
                turnaround = node.hot_turnaround_h if hot else node.turnaround_h
                turnaround *= rng.uniform(0.9, 1.1)
                jobs.append(Job(
                    job_id=jid, node=node.name, arrival_h=arrival,
                    deadline_h=float(arrival + round(turnaround)), hot=hot,
                    weight=cfg.hot_weight if hot else 1.0,
                    max_cpus=node.max_parallel_cpus,
                    true_work=sample_true_work(rng, feats, cfg), features=feats,
                ))
                jid += 1
    jobs.sort(key=lambda j: (j.arrival_h, j.job_id))
    return jobs


def jobs_to_frame(jobs: list[Job]) -> pd.DataFrame:
    rows = []
    for j in jobs:
        r = dict(j.features)
        r.update(job_id=j.job_id, arrival_h=j.arrival_h, deadline_h=j.deadline_h,
                 hot=j.hot, weight=j.weight, true_work=j.true_work)
        rows.append(r)
    return pd.DataFrame(rows)


def history(n_tapeouts: int, seed: int, cfg: ScenarioConfig = DEFAULT) -> pd.DataFrame:
    """A table of past tape-outs (features + actual CPU-hours) for training the runtime model."""
    rng = np.random.default_rng(seed)
    weights = np.array([n.arrivals_per_day for n in cfg.nodes])
    weights = weights / weights.sum()
    rows = []
    for _ in range(n_tapeouts):
        node = cfg.nodes[int(rng.choice(len(cfg.nodes), p=weights))]
        feats = _design_features(rng, node)
        feats["true_work"] = sample_true_work(rng, feats, cfg)
        rows.append(feats)
    return pd.DataFrame(rows)
