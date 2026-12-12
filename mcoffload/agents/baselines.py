"""Heuristic baselines. They read the simulator's per-VM predictions
(``env.estimates``) for the task that is waiting."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .base import SchedulingPolicy


def _argmin_feasible(values: np.ndarray, feasible: np.ndarray) -> Optional[int]:
    if not feasible.any():
        return None
    return int(np.argmin(np.where(feasible, values, np.inf)))


class RandomPolicy(SchedulingPolicy):
    """Uniformly random feasible VM."""

    name = "Random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: Dict[str, np.ndarray], env) -> int:
        idx = np.flatnonzero(env.estimates.feasible)
        return int(self.rng.choice(idx)) if idx.size else env.reject_action


class LocalFirstPolicy(SchedulingPolicy):
    """Earliest predicted finish inside the source cloud; offload only if no
    local VM can host the task."""

    name = "LocalFirst"

    def act(self, obs, env) -> int:
        est, task = env.estimates, env.current_task
        local = est.feasible & (env.system.vm_cloud == task.source_cloud)
        choice = _argmin_feasible(est.finish_time, local if local.any() else est.feasible)
        return env.reject_action if choice is None else choice


class EarliestFinishPolicy(SchedulingPolicy):
    """Earliest predicted finish time across all clouds (latency-greedy)."""

    name = "EarliestFinish"

    def act(self, obs, env) -> int:
        est = env.estimates
        choice = _argmin_feasible(est.finish_time, est.feasible)
        return env.reject_action if choice is None else choice


class CheapestPolicy(SchedulingPolicy):
    """Lowest predicted cost (execution + egress), ignoring deadlines."""

    name = "Cheapest"

    def act(self, obs, env) -> int:
        est = env.estimates
        choice = _argmin_feasible(est.total_cost, est.feasible)
        return env.reject_action if choice is None else choice


class DeadlineAwareCheapestPolicy(SchedulingPolicy):
    """Cheapest VM predicted to meet the deadline; otherwise earliest finish.
    A strong hand-made baseline for the latency-cost trade-off."""

    name = "DeadlineCheapest"

    def act(self, obs, env) -> int:
        est, task = env.estimates, env.current_task
        on_time = est.feasible & (est.finish_time <= task.deadline)
        if on_time.any():
            return int(_argmin_feasible(est.total_cost, on_time))
        choice = _argmin_feasible(est.finish_time, est.feasible)
        return env.reject_action if choice is None else choice


def default_baselines(seed: int = 0):
    return [RandomPolicy(seed), LocalFirstPolicy(), EarliestFinishPolicy(), CheapestPolicy(),
            DeadlineAwareCheapestPolicy()]
