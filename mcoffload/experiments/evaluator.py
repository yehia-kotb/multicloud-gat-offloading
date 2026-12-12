"""Runs policies on identical episodes and compares their metrics."""
from __future__ import annotations

from typing import Iterable, List

import pandas as pd

from ..agents.base import SchedulingPolicy
from ..env.multicloud_env import MultiCloudOffloadingEnv

DEFAULT_EVAL_SEED = 10_000_000  # far from training seeds, so test episodes are unseen


class Evaluator:
    """Evaluates policies on the same task sequences (same seeds) for a fair comparison."""

    def __init__(self, env: MultiCloudOffloadingEnv, base_seed: int = DEFAULT_EVAL_SEED) -> None:
        self.env = env
        self.base_seed = base_seed

    def run_episode(self, policy: SchedulingPolicy, seed: int):
        obs, _ = self.env.reset(seed=seed)
        policy.reset()
        while True:
            obs, _, terminated, truncated, info = self.env.step(policy.act(obs, self.env))
            if terminated or truncated:
                return info, self.env.simulator.metrics.to_dataframe()

    def evaluate(self, policy: SchedulingPolicy, episodes: int = 10) -> pd.DataFrame:
        """One row of summary metrics per episode."""
        rows = []
        for ep in range(episodes):
            info, _ = self.run_episode(policy, self.base_seed + ep)
            rows.append({"policy": policy.name, "episode": ep,
                         "return": info["episode_return"], **info["metrics"]})
        return pd.DataFrame(rows)

    def compare(self, policies: Iterable[SchedulingPolicy], episodes: int = 10) -> pd.DataFrame:
        """Per-episode results for every policy (use :meth:`summarize` for a table)."""
        return pd.concat([self.evaluate(p, episodes) for p in policies], ignore_index=True)

    @staticmethod
    def summarize(results: pd.DataFrame) -> pd.DataFrame:
        """Mean and standard deviation per policy."""
        cols: List[str] = [c for c in results.columns if c not in ("policy", "episode", "tasks")]
        agg = results.groupby("policy")[cols].agg(["mean", "std"])
        return agg.sort_values(("return", "mean"), ascending=False)
