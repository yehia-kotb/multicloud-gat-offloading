"""Training loop: collect rollouts, update PPO, log, evaluate, checkpoint and
stop early when the evaluation return no longer improves."""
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

METRIC_COLUMNS = ["tasks", "deadline_miss_rate", "rejection_rate", "avg_response_time",
                  "p95_response_time", "avg_waiting_time", "total_cost", "execution_cost",
                  "egress_cost", "offload_rate"]
UPDATE_COLUMNS = ["update", "step", "episodes", "elapsed_s", "mean_return_10", "miss_rate_10",
                  "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                  "eval_return", "eval_miss_rate", "eval_cost", "best_eval_return"]


class CsvLog:
    """Appends rows with a FIXED set of columns (missing values left empty).

    When a run starts and the file already exists (for example from an
    earlier run in the same folder), the old file is renamed with a
    timestamp so that each log holds exactly one run. ``append=True`` (used
    when a V2 run is resumed) keeps the existing file and adds to it.
    """

    def __init__(self, path: str, columns: List[str], append: bool = False) -> None:
        self.path = path
        self.columns = columns
        if append and os.path.exists(path):   # resuming a run: keep the file
            return
        if os.path.exists(path):
            stem, ext = os.path.splitext(path)
            os.replace(path, f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}{ext}")
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=columns).writeheader()

    def append(self, row: Dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.columns, restval="",
                           extrasaction="ignore").writerow(row)


class EarlyStopping:
    """Stops when the evaluation return has not improved by more than
    ``min_delta`` (relative) for ``patience`` evaluations in a row."""

    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = -np.inf
        self.bad_evals = 0

    def update(self, value: float) -> bool:
        """Record an evaluation; return True if it is a new best."""
        threshold = self.best + abs(self.best) * self.min_delta if np.isfinite(self.best) else -np.inf
        if value > threshold:
            self.best = value
            self.bad_evals = 0
            return True
        self.bad_evals += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad_evals >= self.patience


class Trainer:
    """Trains a :class:`PPOAgent` on a :class:`MultiCloudOffloadingEnv`.

    Writes to ``out_dir``: ``train_log.csv`` (one row per finished episode),
    ``update_log.csv`` (one row per PPO update), ``last.pt`` (latest model)
    and ``best.pt`` (best evaluation return). With an ``eval_env``, training
    stops early after ``ppo.early_stop_patience`` evaluations without a
    relative improvement of ``ppo.early_stop_min_delta``, and the agent is
    restored to its best weights when training ends.
    """

    def __init__(self, env: MultiCloudOffloadingEnv, agent: PPOAgent, out_dir: str = "runs/exp",
                 eval_env: Optional[MultiCloudOffloadingEnv] = None,
                 eval_episodes: Optional[int] = None, eval_every_updates: Optional[int] = None,
                 seed: int = 0, early_stop_patience: Optional[int] = None) -> None:
        if eval_env is env:
            raise ValueError("eval_env must be a separate environment object (it is reset "
                             "during evaluation, which would break the training episode)")
        cfg = agent.config
        self.env = env
        self.agent = agent
        self.out_dir = out_dir
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes or cfg.eval_episodes
        self.eval_every = eval_every_updates or cfg.eval_every_updates
        patience = cfg.early_stop_patience if early_stop_patience is None else early_stop_patience
        self.stopper = EarlyStopping(patience if eval_env is not None else 0,
                                     cfg.early_stop_min_delta)
        self.seed = seed
        self.builder = GraphBuilder(env.topology)
        self.buffer = RolloutBuffer()
        self.best_eval = -np.inf
        self.episode_rows: List[Dict] = []
        self.stopped_early = False
        self.steps_done = 0
        os.makedirs(out_dir, exist_ok=True)
        priorities = [f"miss_rate_p{p}" for p in range(env.config.workload.num_priorities)]
        append = getattr(self, "_append_logs", False)   # set by TrainerV2 when resuming
        self.train_log = CsvLog(os.path.join(out_dir, "train_log.csv"),
                                ["episode", "step", "return"] + METRIC_COLUMNS + priorities,
                                append=append)
        self.update_log = CsvLog(os.path.join(out_dir, "update_log.csv"), UPDATE_COLUMNS,
                                 append=append)

    @property
    def best_path(self) -> str:
        return os.path.join(self.out_dir, "best.pt")

    def _evaluate(self) -> Dict[str, float]:
        ev = Evaluator(self.eval_env).evaluate(GATPolicy(self.agent), self.eval_episodes)
        return {"eval_return": float(ev["return"].mean()),
                "eval_miss_rate": float(ev["deadline_miss_rate"].mean()),
                "eval_cost": float(ev["total_cost"].mean())}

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
                    self.train_log.append(row)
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
                log.update(self._evaluate())
                if log["eval_return"] > self.best_eval:      # any gain: keep this model
                    self.best_eval = log["eval_return"]
                    self.agent.save(self.best_path)
                self.stopper.update(log["eval_return"])      # only real gains reset patience
                log["best_eval_return"] = self.best_eval
            self.steps_done = steps
            self.update_log.append(log)
            self._print(log)
            self.agent.save(os.path.join(self.out_dir, "last.pt"))
            if self.stopper.should_stop:
                self.stopped_early = True
                print(f"Early stopping: no improvement of more than "
                      f"{100 * cfg.early_stop_min_delta:.1f}% in {self.stopper.patience} "
                      f"evaluations. Best eval_return = {self.best_eval:.3f}", flush=True)
                break
        if os.path.exists(self.best_path) and self.eval_env is not None:
            best = PPOAgent.load(self.best_path, device=str(self.agent.device))
            self.agent.network.load_state_dict(best.network.state_dict())
        else:
            self.agent.save(self.best_path)
        return self.episode_rows

    @staticmethod
    def _print(log: Dict) -> None:
        keys = ("update", "step", "episodes", "mean_return_10", "miss_rate_10",
                "eval_return", "eval_miss_rate", "elapsed_s")
        print(" | ".join(f"{k}={log[k]:.3f}" if isinstance(log[k], float) else f"{k}={log[k]}"
                         for k in keys if k in log), flush=True)
