"""Training loop: collect rollouts, update PPO, log, evaluate and checkpoint."""
from __future__ import annotations

import csv
import os
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ..agents.ppo import GATPolicy, PPOAgent, RolloutBuffer
from ..env.graph import GraphBuilder
from ..env.multicloud_env import MultiCloudOffloadingEnv
from .evaluator import Evaluator


class Trainer:
    """Trains a :class:`PPOAgent` on a :class:`MultiCloudOffloadingEnv`.

    Writes ``train_log.csv`` (one row per finished episode),
    ``update_log.csv`` (one row per PPO update), ``last.pt`` and ``best.pt``
    (best mean evaluation return) to ``out_dir``.
    """

    def __init__(self, env: MultiCloudOffloadingEnv, agent: PPOAgent, out_dir: str = "runs/exp",
                 eval_env: Optional[MultiCloudOffloadingEnv] = None,
                 eval_episodes: int = 5, eval_every_updates: int = 5, seed: int = 0) -> None:
        if eval_env is env:
            raise ValueError("eval_env must be a separate environment object (it is reset "
                             "during evaluation, which would break the training episode)")
        self.env = env
        self.agent = agent
        self.out_dir = out_dir
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.eval_every = eval_every_updates
        self.seed = seed
        self.builder = GraphBuilder(env.topology)
        self.buffer = RolloutBuffer()
        self.best_eval = -np.inf
        self.episode_rows: List[Dict] = []
        os.makedirs(out_dir, exist_ok=True)

    def _append_csv(self, name: str, row: Dict) -> None:
        path = os.path.join(self.out_dir, name)
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def train(self, total_steps: Optional[int] = None,
              callback: Optional[Callable[[Dict], None]] = None) -> List[Dict]:
        cfg = self.agent.config
        total_steps = total_steps or cfg.total_steps
        episode_seed = self.seed * 100_000
        obs, _ = self.env.reset(seed=episode_seed)
        graph = self.builder.build(obs)
        steps, updates, episodes = 0, 0, 0
        t0 = time.time()
        while steps < total_steps:
            self.buffer.clear()
            for _ in range(cfg.rollout_steps):
                action, log_prob, value = self.agent.act(graph)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                self.buffer.add(graph, action, log_prob, value, reward, done)
                steps += 1
                if done:
                    episodes += 1
                    row = {"episode": episodes, "step": steps,
                           "return": info["episode_return"], **info["metrics"]}
                    self.episode_rows.append(row)
                    self._append_csv("train_log.csv", row)
                    if callback:
                        callback(row)
                    episode_seed += 1
                    obs, _ = self.env.reset(seed=episode_seed)
                graph = self.builder.build(obs)
                if steps >= total_steps:
                    break
            last_value = 0.0 if self.buffer.dones[-1] else self.agent.value(graph)
            self.buffer.compute_returns(last_value, cfg.gamma, cfg.gae_lambda)
            stats = self.agent.update(self.buffer)
            updates += 1
            recent = self.episode_rows[-10:]
            log = {"update": updates, "step": steps, "episodes": episodes,
                   "elapsed_s": round(time.time() - t0, 1),
                   "mean_return_10": float(np.mean([r["return"] for r in recent])) if recent else np.nan,
                   "miss_rate_10": float(np.mean([r["deadline_miss_rate"] for r in recent]))
                   if recent else np.nan,
                   **stats}
            if self.eval_env is not None and updates % self.eval_every == 0:
                ev = Evaluator(self.eval_env).evaluate(GATPolicy(self.agent), self.eval_episodes)
                log["eval_return"] = float(ev["return"].mean())
                log["eval_miss_rate"] = float(ev["deadline_miss_rate"].mean())
                log["eval_cost"] = float(ev["total_cost"].mean())
                if log["eval_return"] > self.best_eval:
                    self.best_eval = log["eval_return"]
                    self.agent.save(os.path.join(self.out_dir, "best.pt"))
            self._append_csv("update_log.csv", log)
            print(" | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in log.items()
                             if k in ("update", "step", "episodes", "mean_return_10",
                                      "miss_rate_10", "eval_return", "eval_miss_rate",
                                      "elapsed_s")), flush=True)
            self.agent.save(os.path.join(self.out_dir, "last.pt"))
        if self.eval_env is None or not os.path.exists(os.path.join(self.out_dir, "best.pt")):
            self.agent.save(os.path.join(self.out_dir, "best.pt"))
        return self.episode_rows
