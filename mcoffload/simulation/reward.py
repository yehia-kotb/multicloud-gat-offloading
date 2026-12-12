"""Reward shaping for the scheduling agent."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..config import RewardConfig
from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem
from .metrics import TaskOutcome


class RewardFunction:
    """Turns a :class:`TaskOutcome` into a scalar reward (see :class:`RewardConfig`)."""

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.cost_scale: float = config.cost_scale or 1.0

    def calibrate(self, system: MultiCloudSystem, tasks: Sequence[Task]) -> None:
        """Estimate ``cost_scale`` as the typical cost of one offloaded task
        (execution on a median VM plus egress at the median price), unless fixed."""
        if self.config.cost_scale is not None or not tasks:
            return
        median_price = float(np.median([vm.price_per_core_second / vm.cpu_speed
                                        for vm in system.vms]))
        median_egress = float(np.median(system.network.egress_price_per_gb))
        per_task = [t.cpu_work * median_price + t.data_size_mb / 1024.0 * median_egress
                    for t in tasks]
        self.cost_scale = max(1e-9, float(np.mean(per_task)))

    def _weight(self, priority: int) -> float:
        w = self.config.priority_weights
        return w[min(priority, len(w) - 1)]

    def __call__(self, outcome: TaskOutcome) -> float:
        cfg = self.config
        w = self._weight(outcome.priority)
        if outcome.rejected:
            return -w * cfg.reject_penalty
        rel = max(outcome.deadline - outcome.arrival_time, 1e-6)
        r = w * (cfg.deadline_bonus if outcome.deadline_met else -cfg.miss_penalty)
        r -= cfg.latency_weight * min(outcome.response_time / rel, 5.0)
        r -= cfg.cost_weight * min(outcome.total_cost / self.cost_scale, 10.0)
        return float(r)

    @property
    def scale(self) -> Optional[float]:
        return self.cost_scale
