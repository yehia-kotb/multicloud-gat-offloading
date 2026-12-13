"""High-level experiment runner: train variants, compare them across seeds,
loads and system sizes, with results saved to disk.

Typical use (see ``notebooks/additional_experiments.ipynb``)::

    runner = ExperimentRunner(base_cfg, runs_dir="/content/drive/MyDrive/mcoffload/runs")
    runner.train("gat_ppo_seed1", runner.variant(seed=1))
    runner.train("mlp_ppo_seed1", runner.variant(seed=1, **{"model.encoder": "mlp"}))
    table = runner.compare_seeds({"GAT-PPO": ["gat_ppo", "gat_ppo_seed1"],
                                  "MLP-PPO": ["mlp_ppo", "mlp_ppo_seed1"]})
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..agents.baselines import default_baselines
from ..agents.base import SchedulingPolicy
from ..agents.ppo import GATPolicy, PPOAgent
from ..config import ExperimentConfig
from ..env.multicloud_env import MultiCloudOffloadingEnv
from ..workload import DeadlinePolicy, GoogleTraceParser, GoogleTraceWorkload, WorkloadFactory
from .evaluator import Evaluator
from .trainer import Trainer
from .trainer_v2 import TrainerV2

SUMMARY_METRICS = ["return", "deadline_miss_rate", "miss_rate_p0", "miss_rate_p1", "miss_rate_p2",
                   "avg_response_time", "p95_response_time", "total_cost", "egress_cost",
                   "rejection_rate", "offload_rate"]


class ExperimentRunner:
    """Creates environments, trains named runs and evaluates them.

    Each run lives in ``runs_dir/<name>`` with ``config.json``, the logs,
    ``best.pt`` and, once finished, ``done.json``. :meth:`train` skips a run
    whose ``done.json`` exists, so a notebook can be re-run after a
    disconnect without repeating finished work.
    """

    def __init__(self, base_config: ExperimentConfig, runs_dir: str,
                 device: Optional[str] = None) -> None:
        self.base = base_config
        self.runs_dir = runs_dir
        self.device = device
        self._tables: Dict[Tuple, pd.DataFrame] = {}
        os.makedirs(runs_dir, exist_ok=True)

    # ------------------------------------------------------------------ configs
    def variant(self, **changes: Any) -> ExperimentConfig:
        """Copy of the base config with changes; nested fields use dots,
        e.g. ``variant(seed=1, **{"model.encoder": "mlp"})``."""
        cfg = ExperimentConfig.from_dict(self.base.to_dict())
        for key, value in changes.items():
            target = cfg
            parts = key.split(".")
            for p in parts[:-1]:
                target = getattr(target, p)
            if not hasattr(target, parts[-1]):
                raise AttributeError(f"Unknown config field '{key}'")
            setattr(target, parts[-1], value)
        return cfg

    def _workload(self, cfg: ExperimentConfig):
        if cfg.workload.kind != "google2011":
            return WorkloadFactory.create(cfg)
        key = (tuple(cfg.workload.trace_paths), tuple(cfg.workload.constraint_paths))
        if key not in self._tables:  # parse each set of trace files only once
            self._tables[key] = GoogleTraceParser(cfg.workload.trace_paths,
                                                  cfg.workload.constraint_paths).parse()
        return GoogleTraceWorkload(cfg.workload, DeadlinePolicy(cfg.deadline),
                                   table=self._tables[key])

    def make_env(self, cfg: Optional[ExperimentConfig] = None) -> MultiCloudOffloadingEnv:
        cfg = cfg or self.base
        return MultiCloudOffloadingEnv(cfg, workload=self._workload(cfg))

    def run_dir(self, name: str) -> str:
        return os.path.join(self.runs_dir, name)

    def is_done(self, name: str) -> bool:
        return os.path.exists(os.path.join(self.run_dir(name), "done.json"))

    # ------------------------------------------------------------------ training
    def train(self, name: str, cfg: Optional[ExperimentConfig] = None,
              skip_existing: bool = True) -> Dict[str, Any]:
        """Train run ``name`` with ``cfg`` (default: the base config).

        A config with ``version == "v2"`` (see :meth:`ExperimentConfig.as_v2`)
        is trained with :class:`TrainerV2`: behaviour-cloning warm start and
        ``ppo.num_envs`` parallel environments. A V2 run that was interrupted
        (its folder has ``resume.pt`` but no ``done.json``) continues from its
        last completed update instead of starting again."""
        cfg = cfg or self.base
        out = self.run_dir(name)
        if skip_existing and self.is_done(name):
            with open(os.path.join(out, "done.json"), encoding="utf-8") as f:
                info = json.load(f)
            print(f"[{name}] already finished (best eval_return {info['best_eval_return']}); skipping.")
            return info
        os.makedirs(out, exist_ok=True)
        cfg.save(os.path.join(out, "config.json"))
        env = self.make_env(cfg)
        eval_env = MultiCloudOffloadingEnv(cfg, system=env.system, workload=env.workload)
        agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo, device=self.device, seed=cfg.seed)
        v2 = cfg.version == "v2"
        print(f"[{name}] training on {agent.device}: {cfg.version}, encoder={cfg.model.encoder}, "
              f"seed={cfg.seed}, steps<={cfg.ppo.total_steps}, "
              f"early-stop patience={cfg.ppo.early_stop_patience}"
              + (f", parallel envs={cfg.ppo.num_envs}, queue nodes={cfg.model.queue_nodes}, "
                 f"residual prior={cfg.model.residual_prior}, warm start={cfg.ppo.bc_episodes} episodes"
                 if v2 else ""))
        t0 = time.time()
        if v2:
            envs = [env] + [MultiCloudOffloadingEnv(cfg, system=env.system, workload=env.workload)
                            for _ in range(max(1, cfg.ppo.num_envs) - 1)]
            can_resume = os.path.exists(os.path.join(out, TrainerV2.RESUME_FILE))
            trainer = TrainerV2(envs, agent, out, eval_env=eval_env, seed=cfg.seed,
                                resume=can_resume)
        else:
            trainer = Trainer(env, agent, out, eval_env=eval_env, seed=cfg.seed)
        rows = trainer.train()
        info = {"name": name, "steps": trainer.steps_done,
                "episodes": len(rows),
                "best_eval_return": (float(trainer.best_eval) if np.isfinite(trainer.best_eval)
                                     else None),
                "stopped_early": trainer.stopped_early,
                "minutes": round((time.time() - t0) / 60, 1),
                "encoder": cfg.model.encoder, "seed": cfg.seed, "version": cfg.version}
        with open(os.path.join(out, "done.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        print(f"[{name}] done in {info['minutes']} min, best eval_return {info['best_eval_return']}")
        return info

    # ------------------------------------------------------------------ policies
    def load_policy(self, name: str, label: Optional[str] = None) -> GATPolicy:
        path = os.path.join(self.run_dir(name), "best.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No trained model at {path}")
        return GATPolicy(PPOAgent.load(path, device=self.device), name=label or name)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, policies: Iterable[SchedulingPolicy], cfg: Optional[ExperimentConfig] = None,
                 episodes: int = 20, **tags: Any) -> pd.DataFrame:
        """Per-episode results of every policy on the same test episodes."""
        env = self.make_env(cfg)
        df = Evaluator(env).compare(list(policies), episodes)
        for k, v in tags.items():
            df[k] = v
        return df

    def compare_seeds(self, methods: Dict[str, Sequence[str]], episodes: int = 20,
                      include_baselines: bool = True,
                      reference: Optional[Tuple[str, str]] = None) -> Dict[str, pd.DataFrame]:
        """Evaluate several trained runs per method (one per training seed).

        Returns ``episodes`` (all per-episode rows), ``summary`` (per method:
        mean and std across training seeds of each seed's 20-episode mean;
        baselines have one 'seed') and, if ``reference=(A, B)``, ``test`` with a
        paired Wilcoxon signed-rank test of A vs B over episodes (seed-averaged).
        """
        frames = []
        for method, names in methods.items():
            for seed_idx, name in enumerate(names):
                df = self.evaluate([self.load_policy(name, label=method)], episodes=episodes)
                df["run"], df["seed_idx"] = name, seed_idx
                frames.append(df)
        if include_baselines:
            df = self.evaluate(default_baselines(self.base.seed), episodes=episodes)
            df["run"], df["seed_idx"] = df["policy"], 0
            frames.append(df)
        per_episode = pd.concat(frames, ignore_index=True)
        metrics = [m for m in SUMMARY_METRICS if m in per_episode.columns]
        per_seed = per_episode.groupby(["policy", "seed_idx"])[metrics].mean()
        summary = per_seed.groupby("policy").agg(["mean", "std"])
        summary[("seeds", "n")] = per_seed.groupby("policy").size()
        summary = summary.sort_values(("return", "mean"), ascending=False)
        out = {"episodes": per_episode, "summary": summary}
        if reference:
            out["test"] = self.paired_test(per_episode, *reference)
        return out

    @staticmethod
    def paired_test(per_episode: pd.DataFrame, a: str, b: str,
                    metrics: Sequence[str] = ("return", "deadline_miss_rate", "total_cost")) -> pd.DataFrame:
        """Wilcoxon signed-rank test of policy ``a`` vs ``b`` over test episodes,
        after averaging each episode over training seeds."""
        try:
            from scipy.stats import wilcoxon
        except ImportError as exc:  # pragma: no cover
            raise ImportError("paired_test needs scipy (pip install scipy)") from exc
        rows = []
        for m in metrics:
            xa = per_episode[per_episode.policy == a].groupby("episode")[m].mean()
            xb = per_episode[per_episode.policy == b].groupby("episode")[m].mean()
            common = xa.index.intersection(xb.index)
            diff = (xa[common] - xb[common]).to_numpy()
            p = float("nan") if np.allclose(diff, 0) else float(wilcoxon(xa[common], xb[common]).pvalue)
            rows.append({"metric": m, "mean_a": xa[common].mean(), "mean_b": xb[common].mean(),
                         "mean_diff": diff.mean(), "p_value": p, "episodes": len(common)})
        return pd.DataFrame(rows)

    def load_sweep(self, runs: Dict[str, str], utilizations: Sequence[float],
                   episodes: int = 20, include_baselines: bool = True) -> pd.DataFrame:
        """Evaluate trained runs (``label -> run name``) at other loads."""
        frames = []
        for rho in utilizations:
            cfg = self.variant(**{"workload.target_utilization": float(rho)})
            policies: List[SchedulingPolicy] = [self.load_policy(n, label=l) for l, n in runs.items()]
            if include_baselines:
                policies += default_baselines(self.base.seed)
            frames.append(self.evaluate(policies, cfg, episodes, utilization=rho))
            print(f"utilization {rho:.2f} done")
        return pd.concat(frames, ignore_index=True)

    def transfer(self, runs: Dict[str, str], cloud_counts: Sequence[int],
                 episodes: int = 20, include_baselines: bool = True) -> pd.DataFrame:
        """Evaluate trained runs, without retraining, on systems with other
        numbers of clouds (same VMs per cloud)."""
        frames = []
        for k in cloud_counts:
            cfg = self.base.with_num_clouds(k)
            policies: List[SchedulingPolicy] = [self.load_policy(n, label=l) for l, n in runs.items()]
            if include_baselines:
                policies += default_baselines(self.base.seed)
            frames.append(self.evaluate(policies, cfg, episodes, num_clouds=k))
            print(f"{k} clouds done")
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def table(per_episode: pd.DataFrame, by: Sequence[str],
              metrics: Sequence[str] = ("return", "deadline_miss_rate", "total_cost")) -> pd.DataFrame:
        """Mean and std of metrics grouped by ``by`` (e.g. ['utilization', 'policy'])."""
        return per_episode.groupby(list(by))[list(metrics)].agg(["mean", "std"])
