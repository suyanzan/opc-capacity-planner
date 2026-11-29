"""30-day license capacity look-ahead.

Question it answers: "Given today's queue and the demand we expect over the
next 30 days, how many licenses should we run, and what happens to on-time
delivery at each level?"

Method: Monte Carlo. For each candidate license level and each scenario:
  1. take the T/Os already in the queue (with the work they have done so far)
     and draw their *true* CPU-hours from the runtime model's error band
     (we only know predictions for them, never the truth);
  2. draw the T/Os still to arrive over the horizon from the demand model,
     optionally scaled by a forecast multiplier per day (e.g. a surge);
  3. simulate the chosen scheduler and record late T/Os and cost.
Every license level sees the same scenarios (common random numbers), so the
differences between levels are not noise from different draws.
"""
from __future__ import annotations

import copy
import math
from typing import Callable

import numpy as np
import pandas as pd

from .config import DEFAULT, ScenarioConfig
from .demand import Job, generate_jobs
from .runtime_model import RuntimeModel
from .simulator import Scheduler, simulate


def sample_true_remaining(jobs: list[Job], model: RuntimeModel, rng: np.random.Generator) -> list[Job]:
    """Replace hidden true work of queued jobs by a draw from the model's error band."""
    sigma = (model.log_q90 - model.log_q10) / (2 * 1.2816)
    centre = 0.5 * (model.log_q90 + model.log_q10)
    out = []
    for j in jobs:
        j = copy.deepcopy(j)
        draw = j.pred_work * float(np.exp(rng.normal(centre, sigma)))
        j.true_work = max(draw, j.done_work + 1.0)   # it is not finished, so at least a little is left
        out.append(j)
    return out


def lookahead(queue: list[Job], now_h: float, model: RuntimeModel,
              license_options: list[int], scheduler_factory: Callable[[], Scheduler],
              horizon_days: int = 30, n_scenarios: int = 20,
              rate_multiplier: np.ndarray | None = None,
              cfg: ScenarioConfig = DEFAULT, seed: int = 0) -> pd.DataFrame:
    """Return one row per license level with on-time, lateness and cost statistics."""
    first_day = int(math.ceil(now_h / 24.0))
    fcfg = cfg.with_(days=horizon_days)
    next_id = max((j.job_id for j in queue), default=-1) + 1
    end_h = (first_day + horizon_days) * 24.0
    scenarios = []
    for s in range(n_scenarios):
        rng = np.random.default_rng(seed * 100003 + s)
        cur = sample_true_remaining(queue, model, rng)
        fut = generate_jobs(seed * 100003 + s + 1, fcfg, rate_multiplier=rate_multiplier,
                            start_id=next_id, start_day=first_day)
        fut = model.annotate(fut)
        scenarios.append(cur + fut)

    rows = []
    for L in license_options:
        late, hot_late, w_late, tard, n = [], [], [], [], []
        for jobs in scenarios:
            res = simulate(jobs, scheduler_factory(), L, cfg, start_h=now_h,
                           horizon_h=end_h + cfg.max_drain_days * 24.0)
            # judge T/Os that are due inside the horizon (later ones are next month's problem)
            judged = [j for j in res.jobs if j.deadline_h <= end_h]
            fin = np.array([j.finish_h if j.finished else res.end_h for j in judged])
            dl = np.array([j.deadline_h for j in judged])
            wt = np.array([j.weight for j in judged])
            hot = np.array([j.hot for j in judged])
            lt = fin > dl + 1e-9
            td = np.maximum(fin - dl, 0)
            late.append(lt.sum()); n.append(len(judged))
            w_late.append(cfg.late_penalty * (wt * lt).sum() + cfg.lateness_penalty_per_h * (wt * td).sum())
            hot_late.append((lt & hot).sum()); tard.append(td.sum())
        late, w_late, n = np.array(late), np.array(w_late), np.array(n)
        lic_cost = L * cfg.license_cost_per_day * horizon_days
        late_cost = w_late          # per scenario: late penalties + lateness-hours penalties
        rows.append({
            "licenses": L,
            "on_time_rate": float(np.mean(1 - late / np.maximum(n, 1))),
            "late_tapeouts_mean": float(late.mean()),
            "late_tapeouts_p90": float(np.quantile(late, 0.9)),
            "hot_late_mean": float(np.mean(hot_late)),
            "p_any_hot_late": float(np.mean(np.array(hot_late) > 0)),
            "tardiness_h_mean": float(np.mean(tard)),
            "license_cost": float(lic_cost),
            "late_cost_mean": float(late_cost.mean()),
            "total_cost_mean": float(lic_cost + late_cost.mean()),
        })
    return pd.DataFrame(rows)


def recommend(table: pd.DataFrame, target_on_time: float | None = None) -> dict:
    """Cheapest level overall, and the smallest level that meets an on-time target."""
    best = table.loc[table["total_cost_mean"].idxmin()]
    out = {"min_cost_licenses": int(best["licenses"]), "min_cost": float(best["total_cost_mean"]),
           "on_time_at_min_cost": float(best["on_time_rate"])}
    if target_on_time is not None:
        ok = table[table["on_time_rate"] >= target_on_time]
        out["target_on_time"] = target_on_time
        out["licenses_for_target"] = int(ok["licenses"].min()) if len(ok) else None
    return out


def snapshot(jobs: list[Job], scheduler: Scheduler, licenses: int, at_h: float,
             cfg: ScenarioConfig = DEFAULT) -> list[Job]:
    """Run history up to `at_h` and return the T/Os still waiting at that moment (for demos)."""
    res = simulate(jobs, scheduler, licenses, cfg, horizon_h=at_h)
    return [j for j in res.jobs if j.arrival_h < at_h and not j.finished]
