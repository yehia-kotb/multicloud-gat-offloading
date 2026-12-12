"""Workload from a generic CSV file, for any trace you preprocess yourself
(e.g. Alibaba or Azure).

Required columns::

    arrival_time, source_cloud, required_services, cpu_work,
    memory_gb, disk_gb, data_size_mb, priority

Optional columns: ``required_os`` (empty = any) and ``deadline`` (absolute
seconds; empty = generated). ``required_services`` is a ``;``-separated list
of service ids, e.g. ``"0;3"``.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from ..config import WorkloadConfig
from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem
from .base import DeadlinePolicy, WorkloadSource

REQUIRED_COLUMNS = ["arrival_time", "source_cloud", "required_services", "cpu_work",
                    "memory_gb", "disk_gb", "data_size_mb", "priority"]


class CSVWorkload(WorkloadSource):
    """Replays a random window of ``tasks_per_episode`` rows each episode."""

    def __init__(self, config: WorkloadConfig, deadline_policy: DeadlinePolicy,
                 table: Optional[pd.DataFrame] = None) -> None:
        super().__init__(deadline_policy)
        self.config = config
        if table is None:
            if not config.trace_paths:
                raise ValueError("Set workload.trace_paths to your CSV file(s)")
            table = pd.concat([pd.read_csv(p) for p in config.trace_paths], ignore_index=True)
        missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f"CSV workload is missing columns: {missing}")
        self.table = table.sort_values("arrival_time").reset_index(drop=True)

    @staticmethod
    def _parse_services(value) -> frozenset:
        if isinstance(value, (int, np.integer)):
            return frozenset({int(value)})
        return frozenset(int(s) for s in str(value).split(";") if s.strip() != "")

    def _create_tasks(self, system: MultiCloudSystem, rng: np.random.Generator) -> List[Task]:
        n = min(self.config.tasks_per_episode, len(self.table))
        start = int(rng.integers(0, len(self.table) - n + 1))
        win = self.table.iloc[start:start + n]
        t0 = float(win["arrival_time"].iloc[0])
        scale = self.config.time_scale if self.config.time_scale > 0 else 1.0
        tasks = []
        for i, row in enumerate(win.to_dict("records")):
            req_os = row.get("required_os")
            deadline = row.get("deadline")
            arrival = (float(row["arrival_time"]) - t0) * scale
            tasks.append(Task(
                task_id=i, arrival_time=arrival,
                source_cloud=int(row["source_cloud"]) % system.num_clouds,
                required_services=self._parse_services(row["required_services"]),
                required_os=None if req_os is None or pd.isna(req_os) else int(req_os),
                cpu_work=float(row["cpu_work"]), memory_gb=float(row["memory_gb"]),
                disk_gb=float(row["disk_gb"]), data_size_mb=float(row["data_size_mb"]),
                priority=int(row["priority"]),
                deadline=(float("inf") if deadline is None or pd.isna(deadline)
                          else (float(deadline) - t0) * scale)))
        return tasks
