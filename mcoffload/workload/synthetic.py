"""Synthetic workload with Poisson arrivals and log-normal task sizes."""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import WorkloadConfig
from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem
from .base import DeadlinePolicy, WorkloadSource


def _lognormal(rng: np.random.Generator, mean: float, sigma: float) -> float:
    """Log-normal sample with the given *mean* (not median)."""
    mu = np.log(mean) - sigma ** 2 / 2
    return float(rng.lognormal(mu, sigma))


class SyntheticWorkload(WorkloadSource):
    """Generates tasks that are always feasible on at least one VM.

    The arrival rate is set from ``target_utilization``:
    ``rate = utilization * total_capacity / mean_cpu_work``, so the load
    stays comparable when the number of clouds or VMs changes.
    """

    def __init__(self, config: WorkloadConfig, deadline_policy: DeadlinePolicy) -> None:
        super().__init__(deadline_policy)
        self.config = config

    def arrival_rate(self, system: MultiCloudSystem) -> float:
        cfg = self.config
        return cfg.target_utilization * system.total_capacity / cfg.mean_cpu_work

    def _create_tasks(self, system: MultiCloudSystem, rng: np.random.Generator) -> List[Task]:
        cfg = self.config
        rate = self.arrival_rate(system)
        t = 0.0
        tasks: List[Task] = []
        probs = np.asarray(cfg.priority_probs, dtype=float)
        probs = probs / probs.sum()
        for i in range(cfg.tasks_per_episode):
            t += rng.exponential(1.0 / rate)
            # Anchor on a random VM so the task is feasible somewhere.
            anchor = system.vms[int(rng.integers(system.num_vms))]
            k = int(rng.integers(1, min(cfg.max_services_per_task, len(anchor.services)) + 1))
            services = frozenset(rng.choice(sorted(anchor.services), size=k, replace=False).tolist())
            req_os = anchor.os_id if rng.random() < cfg.os_requirement_prob else None
            memory = min(_lognormal(rng, cfg.mean_memory_gb, 0.7), anchor.memory_gb)
            disk = min(_lognormal(rng, cfg.mean_disk_gb, 0.7), anchor.disk_gb)
            tasks.append(Task(
                task_id=i,
                arrival_time=t,
                source_cloud=int(rng.integers(system.num_clouds)),
                required_services=services,
                required_os=req_os,
                cpu_work=float(np.clip(_lognormal(rng, cfg.mean_cpu_work, cfg.cpu_work_sigma),
                                       cfg.min_cpu_work, cfg.max_cpu_work)),
                memory_gb=memory,
                disk_gb=disk,
                data_size_mb=_lognormal(rng, cfg.mean_data_size_mb, 1.0),
                priority=int(rng.choice(len(probs), p=probs)),
            ))
        return tasks
