"""Rule-based baselines."""
from __future__ import annotations

from ..demand import Job
from ..simulator import Scheduler, greedy_fill


class EDFScheduler(Scheduler):
    """Earliest Deadline First: every hour, the job due soonest gets licenses first."""

    name = "EDF"

    def allocate(self, t: float, active: list[Job]) -> dict[int, int]:
        order = sorted(active, key=lambda j: (j.deadline_h, j.arrival_h, j.job_id))
        return greedy_fill(order, self.licenses)


class FIFOScheduler(Scheduler):
    """First In, First Out: a reference point for how much any deadline awareness buys."""

    name = "FIFO"

    def allocate(self, t: float, active: list[Job]) -> dict[int, int]:
        order = sorted(active, key=lambda j: (j.arrival_h, j.job_id))
        return greedy_fill(order, self.licenses)
