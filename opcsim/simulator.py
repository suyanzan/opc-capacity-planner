"""Hour-by-hour simulator of an OPC compute farm with a fixed license pool.

Model
-----
* The license pool is `licenses` CPUs. One license runs one CPU, so a job
  given k licenses for one hour receives k CPU-hours of work.
* A job can use at most `max_cpus` licenses at once (its parallel width).
* Every hour the scheduler decides how many licenses each waiting job gets.
  Schedulers only see `pred_work` (the runtime model's estimate), never the
  true CPU-hours; a job finishes when it has received its *true* work.
* Licenses freed part-way through an hour are not reassigned until the next
  hour (1-hour granularity, same for every scheduler).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .config import DEFAULT, ScenarioConfig
from .demand import Job


class Scheduler:
    """Base class. Subclasses implement `allocate`."""

    name = "base"

    def reset(self, licenses: int, cfg: ScenarioConfig) -> None:
        self.licenses = licenses
        self.cfg = cfg

    def allocate(self, t: float, active: list[Job]) -> dict[int, int]:
        raise NotImplementedError


def useful_cpus(job: Job) -> int:
    """Licenses worth giving a job this hour: its width, but no more than its believed remaining work."""
    return int(max(1, min(job.max_cpus, math.ceil(job.believed_remaining()))))


def greedy_fill(order: list[Job], free: int, alloc: dict[int, int] | None = None) -> dict[int, int]:
    """Give licenses to jobs in `order`, each up to its useful width, until the pool is empty."""
    alloc = dict(alloc or {})
    for j in order:
        if free <= 0:
            break
        want = useful_cpus(j) - alloc.get(j.job_id, 0)
        if want <= 0:
            continue
        give = min(want, free)
        alloc[j.job_id] = alloc.get(j.job_id, 0) + give
        free -= give
    return alloc


@dataclass
class SimResult:
    scheduler: str
    licenses: int
    jobs: list[Job]
    busy_cpu_hours: float
    end_h: float
    decision_seconds: list[float] = field(default_factory=list)
    utilization_series: list[float] = field(default_factory=list)


def simulate(jobs: list[Job], scheduler: Scheduler, licenses: int,
             cfg: ScenarioConfig = DEFAULT, record_series: bool = False,
             start_h: float = 0.0, horizon_h: float | None = None) -> SimResult:
    """Run one scheduler on (a deep copy of) `jobs`."""
    jobs = copy.deepcopy(jobs)
    scheduler.reset(licenses, cfg)
    pending = sorted(jobs, key=lambda j: j.arrival_h)
    arrived: list[Job] = []
    idx = 0
    t = float(start_h)
    last_arrival = max((j.arrival_h for j in jobs), default=start_h)
    t_stop = horizon_h if horizon_h is not None else max(
        (cfg.days + cfg.max_drain_days) * 24.0, last_arrival + cfg.max_drain_days * 24.0)
    busy = 0.0
    decision_seconds: list[float] = []
    series: list[float] = []

    while t < t_stop:
        while idx < len(pending) and pending[idx].arrival_h <= t:
            arrived.append(pending[idx])
            idx += 1
        active = [j for j in arrived if not j.finished]
        if not active and idx >= len(pending):
            break
        if active:
            t0 = time.perf_counter()
            alloc = scheduler.allocate(t, active)
            decision_seconds.append(time.perf_counter() - t0)
            _check(alloc, active, licenses)
        else:
            alloc = {}
        used = 0.0
        for j in active:
            k = alloc.get(j.job_id, 0)
            if k <= 0:
                continue
            need = j.true_remaining()
            if k >= need:            # finishes inside this hour
                j.finish_h = t + need / k
                j.done_work = j.true_work
                used += need
            else:
                j.done_work += k
                used += k
        busy += used
        if record_series:
            series.append(used / licenses)
        t += 1.0

    end_h = max([j.finish_h for j in jobs if j.finished] + [t])
    return SimResult(scheduler.name, licenses, jobs, busy, end_h, decision_seconds, series)


def _check(alloc: dict[int, int], active: list[Job], licenses: int) -> None:
    ids = {j.job_id: j for j in active}
    total = 0
    for jid, k in alloc.items():
        if jid not in ids:
            raise ValueError(f"scheduler allocated to inactive job {jid}")
        if k < 0 or k > ids[jid].max_cpus:
            raise ValueError(f"job {jid}: {k} licenses outside [0, {ids[jid].max_cpus}]")
        total += k
    if total > licenses:
        raise ValueError(f"allocated {total} > {licenses} licenses")


# ---------------------------------------------------------------- metrics

def metrics(res: SimResult, cfg: ScenarioConfig = DEFAULT) -> dict:
    jobs = res.jobs
    finish = np.array([j.finish_h if j.finished else res.end_h for j in jobs])
    deadline = np.array([j.deadline_h for j in jobs])
    weight = np.array([j.weight for j in jobs])
    hot = np.array([j.hot for j in jobs])
    late = finish > deadline + 1e-9
    tard = np.maximum(finish - deadline, 0.0)
    window = max(res.end_h, 1.0)
    days_window = math.ceil(window / 24.0)
    license_cost = res.licenses * cfg.license_cost_per_day * days_window
    late_cost = cfg.late_penalty * float((weight * late).sum()) \
        + cfg.lateness_penalty_per_h * float((weight * tard).sum())
    return {
        "scheduler": res.scheduler,
        "licenses": res.licenses,
        "n_jobs": len(jobs),
        "on_time_rate": float(1 - late.mean()) if len(jobs) else 1.0,
        "weighted_on_time_rate": float(1 - (weight * late).sum() / weight.sum()) if len(jobs) else 1.0,
        "hot_on_time_rate": float(1 - late[hot].mean()) if hot.any() else float("nan"),
        "n_late": int(late.sum()),
        "total_tardiness_h": float(tard.sum()),
        "unfinished": int(sum(not j.finished for j in jobs)),
        "utilization": float(res.busy_cpu_hours / (res.licenses * window)),
        "decision_ms_mean": 1000 * float(np.mean(res.decision_seconds)) if res.decision_seconds else 0.0,
        "decision_ms_max": 1000 * float(np.max(res.decision_seconds)) if res.decision_seconds else 0.0,
        "license_cost": license_cost,
        "late_cost": late_cost,
        "total_cost": license_cost + late_cost,
    }
