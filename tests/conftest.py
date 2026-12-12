import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcoffload.config import ExperimentConfig  # noqa: E402


@pytest.fixture
def small_config() -> ExperimentConfig:
    cfg = ExperimentConfig.synthetic()
    for c in cfg.infrastructure.clouds:
        c.vms = 4
    cfg.workload.tasks_per_episode = 60
    cfg.model.hidden_dim = 32
    cfg.model.heads = 2
    cfg.model.num_layers = 2
    cfg.ppo.rollout_steps = 64
    cfg.ppo.minibatch_size = 32
    cfg.ppo.epochs = 1
    return cfg


@pytest.fixture
def fake_google_trace(tmp_path):
    """Small gzip files in the exact Google 2011 task_events / task_constraints schema
    (no header, 13 and 6 columns)."""
    rng = np.random.default_rng(0)
    events, constraints = [], []
    t = 600_000_000  # microseconds
    for job in range(1000, 1030):
        for idx in range(3):
            t += int(rng.integers(1_000_000, 5_000_000))
            prio = int(rng.integers(0, 12))
            req = [round(rng.uniform(0.01, 0.1), 4), round(rng.uniform(0.005, 0.05), 4),
                   round(rng.uniform(0.0001, 0.01), 5)]
            sched = t + int(rng.integers(0, 2_000_000))
            fin = sched + int(rng.integers(5_000_000, 120_000_000))
            for ts, ev, machine in ((t, 0, None), (sched, 1, 42), (fin, 4, 42)):
                events.append([ts, None, job, idx, machine, ev, f"user{job}", job % 4, prio,
                               *req, 0])
            if rng.random() < 0.7:
                attr = ["GK", "Ql", "nZ", "w5", "P8"][int(rng.integers(5))]
                constraints.append([t, job, idx, 1, attr, 2])
    ev_path = tmp_path / "task_events.csv.gz"
    cons_path = tmp_path / "task_constraints.csv.gz"
    pd.DataFrame(events).to_csv(ev_path, header=False, index=False)
    pd.DataFrame(constraints).to_csv(cons_path, header=False, index=False)
    return str(ev_path), str(cons_path)
