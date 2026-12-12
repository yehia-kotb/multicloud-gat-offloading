"""Abstract workload source and deadline policy."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from ..config import DeadlineConfig
from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem


class DeadlinePolicy:
    """Assigns real-time deadlines to tasks.

    Public traces do not record deadlines, so they are generated:
    ``deadline = arrival + max(min_rel, slack * reference_run_time)`` with
    ``slack ~ U(slack_ranges[priority])``. Higher priorities get tighter
    ranges by default.
    """

    def __init__(self, config: DeadlineConfig) -> None:
        self.config = config

    def assign(self, task: Task, rng: np.random.Generator) -> None:
        ranges = self.config.slack_ranges
        lo, hi = ranges[min(task.priority, len(ranges) - 1)]
        slack = rng.uniform(lo, hi)
        rel = max(self.config.min_relative_deadline, slack * task.cpu_work)
        task.deadline = task.arrival_time + rel


class WorkloadSource(ABC):
    """Produces the list of tasks for one episode."""

    def __init__(self, deadline_policy: DeadlinePolicy) -> None:
        self.deadline_policy = deadline_policy

    @abstractmethod
    def _create_tasks(self, system: MultiCloudSystem, rng: np.random.Generator) -> List[Task]:
        """Return tasks (deadlines may be left at infinity)."""

    def generate(self, system: MultiCloudSystem, rng: np.random.Generator) -> List[Task]:
        """Tasks sorted by arrival, re-indexed 0..N-1, all with deadlines."""
        tasks = sorted(self._create_tasks(system, rng), key=lambda t: t.arrival_time)
        for i, t in enumerate(tasks):
            t.task_id = i
            t.reset_runtime_state()
            if not np.isfinite(t.deadline):
                self.deadline_policy.assign(t, rng)
        return tasks
