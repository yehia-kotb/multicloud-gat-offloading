"""Workload built from the Google cluster trace (2011, version 2).

Download one or more parts with ``scripts/download_google_trace.sh``::

    gs://clusterdata-2011-2/task_events/part-00000-of-00500.csv.gz
    gs://clusterdata-2011-2/task_constraints/part-00000-of-00500.csv.gz

Mapping to the model:

=====================  =========================================================
Model field            Trace source
=====================  =========================================================
arrival_time           SUBMIT event time (re-based, optionally rescaled)
cpu_work               FINISH time - SCHEDULE time (seconds)
memory_gb / disk_gb    normalised request * reference machine size
priority               trace priority 0-11 -> 3 levels (0-1, 2-8, 9-11)
required_services      task_constraints attribute names (most frequent ones)
source_cloud           job id modulo number of clouds (a job stays together)
required_os            *synthetic* (not in trace)
data_size_mb           *synthetic* (not in trace)
deadline               *synthetic* (see :class:`DeadlinePolicy`)
=====================  =========================================================
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import WorkloadConfig
from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem
from .base import DeadlinePolicy, WorkloadSource
from .synthetic import _lognormal

TASK_EVENT_COLUMNS = [
    "timestamp", "missing_info", "job_id", "task_index", "machine_id", "event_type",
    "user", "scheduling_class", "priority", "cpu_request", "memory_request",
    "disk_request", "different_machine",
]
CONSTRAINT_COLUMNS = ["timestamp", "job_id", "task_index", "operator", "attribute", "value"]

EVENT_SUBMIT, EVENT_SCHEDULE, EVENT_FINISH = 0, 1, 4
_MAX_TS = 2 ** 63 - 1


def map_priority(trace_priority: int) -> int:
    """Google 2011 priorities 0-11 -> 0 (free), 1 (middle), 2 (production+)."""
    if trace_priority <= 1:
        return 0
    if trace_priority <= 8:
        return 1
    return 2


class GoogleTraceParser:
    """Turns raw trace files into one row per completed task."""

    def __init__(self, task_event_paths: Sequence[str],
                 constraint_paths: Sequence[str] = ()) -> None:
        if not task_event_paths:
            raise ValueError("Give at least one task_events file (workload.trace_paths)")
        self.task_event_paths = list(task_event_paths)
        self.constraint_paths = list(constraint_paths)

    def parse(self) -> pd.DataFrame:
        ev = pd.concat([pd.read_csv(p, header=None, names=TASK_EVENT_COLUMNS)
                        for p in self.task_event_paths], ignore_index=True)
        ev = ev[(ev["timestamp"] > 0) & (ev["timestamp"] < _MAX_TS)]
        key = ["job_id", "task_index"]

        submit = (ev[ev.event_type == EVENT_SUBMIT]
                  .sort_values("timestamp").groupby(key).first()
                  [["timestamp", "priority", "scheduling_class",
                    "cpu_request", "memory_request", "disk_request"]]
                  .rename(columns={"timestamp": "submit_ts"}))
        sched = (ev[ev.event_type == EVENT_SCHEDULE].groupby(key)["timestamp"].last()
                 .rename("schedule_ts"))
        finish = (ev[ev.event_type == EVENT_FINISH].groupby(key)["timestamp"].last()
                  .rename("finish_ts"))
        df = submit.join(sched, how="inner").join(finish, how="inner").reset_index()
        df["runtime_s"] = (df["finish_ts"] - df["schedule_ts"]) / 1e6
        df = df[(df["runtime_s"] > 0)].dropna(subset=["memory_request", "disk_request"])
        df["constraints"] = [()] * len(df)

        if self.constraint_paths:
            cons = pd.concat([pd.read_csv(p, header=None, names=CONSTRAINT_COLUMNS)
                              for p in self.constraint_paths], ignore_index=True)
            grouped = cons.groupby(key)["attribute"].apply(lambda s: tuple(sorted(set(s))))
            df = df.set_index(key)
            df["constraints"] = grouped.reindex(df.index)
            df["constraints"] = df["constraints"].apply(
                lambda v: v if isinstance(v, tuple) else ())
            df = df.reset_index()
        return df.sort_values("submit_ts").reset_index(drop=True)


class GoogleTraceWorkload(WorkloadSource):
    """Each episode replays a random contiguous window of trace tasks.

    Set ``workload.time_scale`` to ``0`` to rescale inter-arrival times so
    that the offered load equals ``workload.target_utilization`` of the
    system capacity. Any positive value multiplies trace times directly.
    """

    def __init__(self, config: WorkloadConfig, deadline_policy: DeadlinePolicy,
                 table: Optional[pd.DataFrame] = None) -> None:
        super().__init__(deadline_policy)
        self.config = config
        self.table = table if table is not None else GoogleTraceParser(
            config.trace_paths, config.constraint_paths).parse()
        if len(self.table) == 0:
            raise ValueError("No completed tasks found in the trace files")
        self._service_map: Optional[Dict[str, int]] = None
        self.adjusted_tasks = 0

    def _build_service_map(self, num_services: int) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for attrs in self.table["constraints"]:
            for a in attrs:
                counts[a] = counts.get(a, 0) + 1
        top = sorted(counts, key=lambda a: (-counts[a], a))[:num_services]
        return {a: i for i, a in enumerate(top)}

    def _create_tasks(self, system: MultiCloudSystem, rng: np.random.Generator) -> List[Task]:
        cfg = self.config
        if self._service_map is None:
            self._service_map = self._build_service_map(system.num_services)
        n = min(cfg.tasks_per_episode, len(self.table))
        start = int(rng.integers(0, len(self.table) - n + 1))
        win = self.table.iloc[start:start + n]

        work = np.clip(win["runtime_s"].to_numpy(float), cfg.min_cpu_work, cfg.max_cpu_work)
        arrivals = (win["submit_ts"].to_numpy(float) - win["submit_ts"].iloc[0]) / 1e6
        if cfg.time_scale > 0:
            arrivals = arrivals * cfg.time_scale
        else:  # rescale to the target utilisation
            span = max(arrivals[-1], 1e-6)
            wanted_span = work.sum() / (cfg.target_utilization * system.total_capacity)
            arrivals = arrivals * (wanted_span / span)

        tasks: List[Task] = []
        for i, (row, w, a) in enumerate(zip(win.itertuples(index=False), work, arrivals)):
            services = frozenset(self._service_map[c] for c in row.constraints
                                 if c in self._service_map)
            if not services:
                services = frozenset({int(rng.integers(system.num_services))})
            req_os = (int(rng.integers(system.num_os))
                      if rng.random() < cfg.os_requirement_prob else None)
            task = Task(
                task_id=i, arrival_time=float(a),
                source_cloud=int(row.job_id % system.num_clouds),
                required_services=services, required_os=req_os, cpu_work=float(w),
                memory_gb=float(row.memory_request * cfg.reference_memory_gb),
                disk_gb=float(row.disk_request * cfg.reference_disk_gb),
                data_size_mb=_lognormal(rng, cfg.mean_data_size_mb, 1.0),
                priority=map_priority(int(row.priority)))
            self._make_feasible(task, system, rng)
            tasks.append(task)
        return tasks

    def _make_feasible(self, task: Task, system: MultiCloudSystem,
                       rng: np.random.Generator) -> None:
        """If no VM can host the task, relax it to the closest VM's offer."""
        if system.feasibility_mask(task).any():
            return
        self.adjusted_tasks += 1
        overlaps = [len(task.required_services & vm.services) for vm in system.vms]
        vm = system.vms[int(np.argmax(overlaps))]
        kept = task.required_services & vm.services
        task.required_services = kept if kept else frozenset(
            {sorted(vm.services)[int(rng.integers(len(vm.services)))]})
        if task.required_os is not None and task.required_os != vm.os_id:
            task.required_os = vm.os_id
        task.memory_gb = min(task.memory_gb, vm.memory_gb)
        task.disk_gb = min(task.disk_gb, vm.disk_gb)
