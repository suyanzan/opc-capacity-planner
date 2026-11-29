"""Reinforcement-learning dispatcher (policy gradient, pure numpy).

Policy
------
Every hour each waiting job gets a score  s_j = theta . phi_j  from a small
feature vector (slack, time to deadline, remaining work, hot lot, node,
"cannot make it any more", waiting time). Licenses are handed out in score
order, each job up to its parallel width.

During training the order is *sampled* from a Plackett-Luce distribution
(softmax without replacement), which makes the policy stochastic and lets us
use REINFORCE. At evaluation the order is simply the sort by score.

Training
--------
REINFORCE with return-to-go (discount gamma per hour). Each update uses a
batch of episodes that share the same demand seed (common random numbers),
and the baseline at hour t is the batch-mean return-to-go at hour t. Reward:
when a job finishes, -w_j if it is late, minus a small tardiness term.

Training seeds never overlap with evaluation seeds (see experiments.py).

A PPO agent from Stable-Baselines3 with a neural policy is the natural next
step; this linear policy keeps the result small enough to read and explain.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import DEFAULT, ScenarioConfig
from ..demand import Job, generate_jobs
from ..simulator import Scheduler, greedy_fill, simulate, useful_cpus

FEATURE_NAMES = ["slack_days", "due_in_days", "min_run_days", "hot", "is_L22", "hopeless", "waited_days"]


def job_features(t: float, j: Job) -> np.ndarray:
    min_run_h = j.believed_remaining() / j.max_cpus
    due_in_h = j.deadline_h - t
    slack_h = due_in_h - min_run_h
    return np.array([
        slack_h / 24.0,
        due_in_h / 24.0,
        min_run_h / 24.0,
        1.0 if j.hot else 0.0,
        1.0 if j.node == "L22" else 0.0,
        1.0 if slack_h < 0 else 0.0,
        (t - j.arrival_h) / 24.0,
    ])


class RLScheduler(Scheduler):
    name = "RL"

    def __init__(self, theta: np.ndarray | None = None, train: bool = False, seed: int = 0):
        self.theta = np.zeros(len(FEATURE_NAMES)) if theta is None else np.asarray(theta, float)
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.trace: list[tuple[float, np.ndarray]] = []

    def reset(self, licenses, cfg):
        super().reset(licenses, cfg)
        self.trace = []

    def allocate(self, t: float, active: list[Job]) -> dict[int, int]:
        phi = np.stack([job_features(t, j) for j in active])
        score = phi @ self.theta
        if not self.train:
            order = np.lexsort((np.array([j.job_id for j in active]), -score))
            return greedy_fill([active[i] for i in order], self.licenses)

        # sample a Plackett-Luce ranking, but only as far as licenses last
        remaining = list(range(len(active)))
        free = self.licenses
        grad = np.zeros_like(self.theta)
        alloc: dict[int, int] = {}
        while remaining and free > 0:
            s = score[remaining]
            p = np.exp(s - s.max())
            p /= p.sum()
            k = int(self.rng.choice(len(remaining), p=p))
            grad += phi[remaining[k]] - p @ phi[remaining]
            j = active[remaining.pop(k)]
            give = min(useful_cpus(j), free)
            alloc[j.job_id] = give
            free -= give
        self.trace.append((t, grad))
        return alloc


# ---------------------------------------------------------------- training

def episode_rewards(jobs: list[Job], end_h: float, tard_coef: float = 0.02) -> dict[int, float]:
    """Reward per hour index: paid when each job finishes (or at the end if it never does)."""
    r: dict[int, float] = {}
    for j in jobs:
        fin = j.finish_h if j.finished else end_h
        late = fin > j.deadline_h + 1e-9
        val = -j.weight * (float(late) + tard_coef * max(fin - j.deadline_h, 0.0))
        h = int(math.floor(fin))
        r[h] = r.get(h, 0.0) + val
    return r


def returns_to_go(times: list[float], rewards: dict[int, float], gamma: float, end_h: float) -> np.ndarray:
    H = int(math.ceil(end_h)) + 2
    rew = np.zeros(H)
    for h, v in rewards.items():
        rew[min(h, H - 1)] += v
    g = np.zeros(H + 1)
    for h in range(H - 1, -1, -1):
        g[h] = rew[h] + gamma * g[h + 1]
    return np.array([g[int(t)] for t in times])


@dataclass
class TrainLog:
    theta: list[float]
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def train_rl(annotate, cfg: ScenarioConfig = DEFAULT, licenses: int | None = None,
             iterations: int = 60, batch: int = 6, gamma: float = 0.98, lr: float = 0.05,
             train_seeds: range = range(1000, 2000), episode_days: int = 10,
             validate=None, eval_every: int = 25,
             seed: int = 0, verbose: bool = False) -> TrainLog:
    """Train the linear RL dispatcher.

    annotate: function(list[Job], seed) -> list[Job] that sets pred_work (the runtime model).
    validate: optional function(theta) -> score (higher is better) on validation seeds;
              when given, the best checkpoint (not the last) is returned.
    """
    licenses = licenses or cfg.licenses
    ecfg = cfg.with_(days=episode_days)
    rng = np.random.default_rng(seed)
    theta = np.zeros(len(FEATURE_NAMES))
    m, v = np.zeros_like(theta), np.zeros_like(theta)   # Adam state
    b1, b2 = 0.9, 0.999
    log = TrainLog(theta=theta.tolist())
    best_theta, best_score = theta.copy(), -np.inf
    t_start = time.perf_counter()
    seeds = list(train_seeds)
    for it in range(1, iterations + 1):
        dseed = seeds[int(rng.integers(len(seeds)))]
        jobs = annotate(generate_jobs(dseed, ecfg), dseed)
        traces, rtg, totals = [], [], []
        for b in range(batch):
            pol = RLScheduler(theta, train=True, seed=int(rng.integers(1 << 31)))
            res = simulate(jobs, pol, licenses, ecfg)
            rew = episode_rewards(res.jobs, res.end_h)
            times = [t for t, _ in pol.trace]
            traces.append(pol.trace)
            rtg.append(dict(zip(times, returns_to_go(times, rew, gamma, res.end_h))))
            totals.append(sum(rew.values()))
        # time-indexed baseline across the batch
        all_t = sorted({t for d in rtg for t in d})
        base = {t: np.mean([d[t] for d in rtg if t in d]) for t in all_t}
        adv = [{t: d[t] - base[t] for t in d} for d in rtg]
        scale = np.std([a for d in adv for a in d.values()]) + 1e-8
        grad = np.zeros_like(theta)
        for tr, a in zip(traces, adv):
            for t, g in tr:
                grad += (a[t] / scale) * g
        grad /= batch
        # Adam ascent
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        theta = theta + lr * (m / (1 - b1 ** it)) / (np.sqrt(v / (1 - b2 ** it)) + 1e-8)
        entry = {"iteration": it, "mean_episode_reward": float(np.mean(totals)), "theta": theta.tolist()}
        if validate is not None and (it % eval_every == 0 or it == iterations):
            score = float(validate(theta))
            entry["validation_score"] = score
            if score > best_score:
                best_theta, best_score = theta.copy(), score
        log.history.append(entry)
        if verbose:
            print(it, round(float(np.mean(totals)), 2), entry.get("validation_score", ""), np.round(theta, 2))
    log.theta = (best_theta if validate is not None else theta).tolist()
    log.seconds = time.perf_counter() - t_start
    return log


def save_policy(log: TrainLog, path: str) -> None:
    with open(path, "w") as f:
        json.dump({"features": FEATURE_NAMES, "theta": log.theta,
                   "train_seconds": log.seconds, "history": log.history}, f, indent=1)


def load_policy(path: str) -> RLScheduler:
    with open(path) as f:
        d = json.load(f)
    return RLScheduler(np.array(d["theta"]))
