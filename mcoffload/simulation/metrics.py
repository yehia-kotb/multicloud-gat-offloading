"""Per-task outcomes and episode-level metrics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class TaskOutcome:
    """What happened to one task."""

    task_id: int
    priority: int
    source_cloud: int
    arrival_time: float
    deadline: float
    rejected: bool
    vm_id: Optional[int] = None
    cloud_id: Optional[int] = None
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    transfer_time: float = 0.0
    execution_time: float = 0.0
    execution_cost: float = 0.0
    egress_cost: float = 0.0

    @property
    def offloaded(self) -> bool:
        return self.cloud_id is not None and self.cloud_id != self.source_cloud

    @property
    def response_time(self) -> Optional[float]:
        return None if self.finish_time is None else self.finish_time - self.arrival_time

    @property
    def waiting_time(self) -> Optional[float]:
        if self.start_time is None:
            return None
        return self.start_time - self.arrival_time - self.transfer_time

    @property
    def deadline_met(self) -> bool:
        return self.finish_time is not None and self.finish_time <= self.deadline + 1e-9

    @property
    def total_cost(self) -> float:
        return self.execution_cost + self.egress_cost


class MetricsCollector:
    """Collects :class:`TaskOutcome` records and summarises them."""

    def __init__(self, num_priorities: int = 3) -> None:
        self.num_priorities = num_priorities
        self.outcomes: List[TaskOutcome] = []

    def reset(self) -> None:
        self.outcomes = []

    def record(self, outcome: TaskOutcome) -> None:
        self.outcomes.append(outcome)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for o in self.outcomes:
            d = asdict(o)
            d.update(response_time=o.response_time, waiting_time=o.waiting_time,
                     deadline_met=o.deadline_met, offloaded=o.offloaded,
                     total_cost=o.total_cost)
            rows.append(d)
        return pd.DataFrame(rows)

    def summary(self) -> Dict[str, float]:
        """Headline metrics. A rejected task counts as a deadline miss."""
        n = len(self.outcomes)
        if n == 0:
            return {"tasks": 0}
        done = [o for o in self.outcomes if not o.rejected]
        met = [o.deadline_met for o in self.outcomes]
        resp = [o.response_time for o in done if o.response_time is not None]
        out: Dict[str, float] = {
            "tasks": n,
            "deadline_miss_rate": 1.0 - float(np.mean(met)),
            "rejection_rate": 1.0 - len(done) / n,
            "avg_response_time": float(np.mean(resp)) if resp else float("nan"),
            "p95_response_time": float(np.percentile(resp, 95)) if resp else float("nan"),
            "avg_waiting_time": float(np.mean([o.waiting_time for o in done
                                               if o.waiting_time is not None]))
            if done else float("nan"),
            "total_cost": float(sum(o.total_cost for o in done)),
            "execution_cost": float(sum(o.execution_cost for o in done)),
            "egress_cost": float(sum(o.egress_cost for o in done)),
            "offload_rate": float(np.mean([o.offloaded for o in done])) if done else 0.0,
        }
        for p in range(self.num_priorities):  # always present, NaN if no task of p
            group = [o for o in self.outcomes if o.priority == p]
            out[f"miss_rate_p{p}"] = (1.0 - float(np.mean([o.deadline_met for o in group]))
                                      if group else float("nan"))
        return out
