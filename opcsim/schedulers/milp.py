"""Rolling-horizon MILP scheduler (solved with HiGHS via scipy.optimize.milp).

At each re-plan the scheduler solves, for the jobs currently waiting:

    maximise   sum_j  w_j * z_j                               (weighted on-time T/Os)
             + eps_j * sum_{j,s} w_j * (S - s)/S * y_js / R_j  (prefer early work; a larger
                                                               eps_j for T/Os that can no longer
                                                               make their date, to limit tardiness)

    s.t.       sum_j y_js                 <= L * dt            (license pool per slot)
               0 <= y_js                  <= cap_j * dt        (job parallel width)
               sum_s y_js                 <= R_j               (no more than the remaining work)
               sum_{s : slot s ends <= D_j} y_js >= R_j * z_j  (z_j = 1  =>  done by its deadline)
               z_j in {0, 1}

y_js = CPU-hours given to job j in slot s, R_j = believed remaining CPU-hours.
The key thing it can do that EDF cannot: knowingly give up on a T/O that
cannot make its date so that several others can.

It re-plans whenever a new T/O arrives and at least every `replan_h` hours.

Execution (default "priority"): the T/Os the plan can deliver on time run
first, earliest deadline first, each at full width; the T/Os it gave up on
run on what is left. Running at full width rather than following the plan's
exact CPU-hours keeps slack in hand when a job turns out bigger than
predicted. execution="plan" follows the plan's CPU-hours exactly instead.

Trade-off knob: `rescue_h`. A given-up T/O stays at the back of the queue
until it is `rescue_h` hours past due, then rejoins the normal order. inf
(default) maximises on-time T/Os; small values cut tardiness of the given-up
T/Os but give back most of the gain under overload.

Defaults (P50 plan, no buffer, "priority") were picked on development seeds
500-509, which are disjoint from the evaluation seeds.

Using OR-Tools CP-SAT instead is a drop-in change of `_solve` (same model,
integer y in license-hours).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..demand import Job
from ..simulator import Scheduler, greedy_fill, useful_cpus


class MILPScheduler(Scheduler):
    name = "MILP"

    def __init__(self, slot_h: float = 2.0, horizon_h: float = 96.0, replan_h: float = 4.0,
                 time_limit_s: float = 5.0, eps: float = 0.05, eps_late: float = 0.5,
                 buffer_h: float = 0.0, safety: float = 0.0, execution: str = "priority",
                 rescue_h: float = float("inf")):
        self.slot_h = slot_h
        self.horizon_h = horizon_h
        self.replan_h = replan_h
        self.time_limit_s = time_limit_s
        self.eps = eps
        self.eps_late = eps_late
        self.buffer_h = buffer_h      # plan to finish this many hours before the deadline
        self.safety = safety          # 0 = plan on P50, 1 = plan on P90 (linear in between)
        self.rescue_h = rescue_h
        self.execution = execution    # "priority": plan picks who goes first; "plan": follow y exactly
        if execution not in ("priority", "plan"):
            raise ValueError(execution)

    def reset(self, licenses, cfg):
        super().reset(licenses, cfg)
        self.plan_t0: float | None = None
        self.plan: dict[int, np.ndarray] = {}
        self.on_time: set[int] = set()
        self.known: set[int] = set()
        self.solve_status: list[int] = []
        self.solve_seconds: list[float] = []

    # ------------------------------------------------------------------
    def allocate(self, t: float, active: list[Job]) -> dict[int, int]:
        ids = {j.job_id for j in active}
        new_arrival = bool(ids - self.known)
        if self.plan_t0 is None or new_arrival or t - self.plan_t0 >= self.replan_h:
            self._solve(t, active)
            self.known = ids

        def given_up(j: Job) -> bool:
            # a T/O the plan gave up on goes to the back of the queue -- but only until it is
            # `rescue_h` hours past due, then it rejoins the normal order so it cannot starve
            return j.job_id not in self.on_time and t - j.deadline_h < self.rescue_h

        order = sorted(active, key=lambda j: (given_up(j), j.deadline_h, j.job_id))
        if self.execution == "priority":
            return greedy_fill(order, self.licenses)
        s = int((t - self.plan_t0) // self.slot_h)
        alloc: dict[int, int] = {}
        free = self.licenses
        for j in active:
            row = self.plan.get(j.job_id)
            if row is None or s >= len(row):
                continue
            k = min(int(math.floor(row[s] / self.slot_h + 1e-6)), useful_cpus(j), free)
            if k > 0:
                alloc[j.job_id] = k
                free -= k
        return greedy_fill(order, free, alloc)

    # ------------------------------------------------------------------
    def _solve(self, t0: float, jobs: list[Job]) -> None:
        dt = self.slot_h
        S = int(math.ceil(self.horizon_h / dt))
        n = len(jobs)
        infl = np.array([1.0 + self.safety * (j.pred_p90 / j.pred_work - 1.0) if j.pred_work > 0 else 1.0
                         for j in jobs])
        R = np.array([j.believed_remaining() for j in jobs]) * infl
        cap = np.array([j.max_cpus for j in jobs], dtype=float)
        w = np.array([j.weight for j in jobs])
        # slots that end on or before each job's deadline
        n_ok = np.array([int(np.clip(math.floor((j.deadline_h - self.buffer_h - t0) / dt + 1e-9), 0, S))
                         for j in jobs])

        ny = n * S
        nvar = ny + n

        def yi(j, s):
            return j * S + s

        # objective (milp minimises)
        c = np.zeros(nvar)
        decay = (S - np.arange(S)) / S
        hopeless = cap * dt * n_ok < R - 1e-6     # cannot make its date any more
        for j in range(n):
            e = self.eps_late if hopeless[j] else self.eps
            c[yi(j, 0):yi(j, 0) + S] = -e * w[j] * decay / max(R[j], 1.0)
        c[ny:] = -w

        rows, cols, vals = [], [], []
        lb, ub = [], []
        r = 0
        # pool capacity per slot
        for s in range(S):
            for j in range(n):
                rows.append(r); cols.append(yi(j, s)); vals.append(1.0)
            lb.append(-np.inf); ub.append(self.licenses * dt); r += 1
        # total work per job
        for j in range(n):
            for s in range(S):
                rows.append(r); cols.append(yi(j, s)); vals.append(1.0)
            lb.append(-np.inf); ub.append(R[j]); r += 1
        # on-time indicator: sum_{s < n_ok} y - R z >= 0
        for j in range(n):
            for s in range(n_ok[j]):
                rows.append(r); cols.append(yi(j, s)); vals.append(1.0)
            rows.append(r); cols.append(ny + j); vals.append(-R[j])
            lb.append(0.0); ub.append(np.inf); r += 1

        A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
        y_ub = np.repeat(cap * dt, S)
        z_ub = np.where(hopeless, 0.0, 1.0)  # impossible jobs: z fixed to 0
        bounds = Bounds(np.zeros(nvar), np.concatenate([y_ub, z_ub]))
        integrality = np.concatenate([np.zeros(ny), np.ones(n)])
        t_solve = time.perf_counter()
        res = milp(c, constraints=LinearConstraint(A, lb, ub), bounds=bounds,
                   integrality=integrality, options={"time_limit": self.time_limit_s, "disp": False})
        self.solve_seconds.append(time.perf_counter() - t_solve)
        self.solve_status.append(int(res.status))
        self.plan_t0 = t0
        if res.x is None:          # no solution in time: fall back to EDF for this window
            self.plan, self.on_time = {}, set()
            return
        x = res.x
        self.plan = {j.job_id: x[yi(k, 0):yi(k, 0) + S] for k, j in enumerate(jobs)}
        self.on_time = {j.job_id for k, j in enumerate(jobs) if x[ny + k] > 0.5}
