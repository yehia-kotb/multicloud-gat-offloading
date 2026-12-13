"""V2 training: behaviour-cloning warm start, parallel environments with one
batched forward pass per step (fast on a GPU), and learning-rate decay.

The V1 :class:`~mcoffload.experiments.trainer.Trainer` is unchanged; this
module only adds to it. Use it through
``ExperimentRunner.train(name, cfg.as_v2())`` or directly::

    envs = [MultiCloudOffloadingEnv(cfg, ...) for _ in range(cfg.ppo.num_envs)]
    trainer = TrainerV2(envs, agent, out_dir, eval_env=eval_env, seed=cfg.seed)
    trainer.train()
"""
from __future__ import annotations

import csv
import os
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

from ..agents.baselines import default_baselines
from ..agents.ppo import PPOAgent, RolloutBuffer
from ..env.graph import GraphBuilder
from ..env.multicloud_env import MultiCloudOffloadingEnv
from .trainer import CsvLog, Trainer

BC_SEED_OFFSET = 90_000   # teacher episodes use seeds apart from training episodes


def share_calibration(envs: Sequence[MultiCloudOffloadingEnv]) -> None:
    """Give every environment the reward cost scale of the first one, so all
    parallel environments score cost on the same scale."""
    first = envs[0]
    if not first._calibrated:
        raise RuntimeError("reset the first environment before sharing its calibration")
    for env in envs[1:]:
        env.reward_fn.cost_scale = first.reward_fn.cost_scale
        env._calibrated = True


class BehaviourCloning:
    """Warm start: train the policy to imitate a heuristic teacher and the value
    head to predict the teacher's discounted returns.

    The imitation target is uniform over all actions that are as good as the
    teacher's (ties between identical idle VMs), and "accuracy" counts a choice
    as correct if it is one of them. The value loss is divided by the variance
    of the returns so that it does not dominate the imitation loss.

    With heuristic-residual scoring (``ModelConfig.residual_prior``) the
    untrained policy already *is* the heuristic, and imitating it can only
    perturb it, so only the critic is trained (``imitate=None`` decides this
    automatically). The policy's correction layers start at zero, so training
    the shared encoder for the critic leaves the policy unchanged.
    A separate optimiser (``lr``) is used, so PPO starts with a fresh one."""

    def __init__(self, env: MultiCloudOffloadingEnv, agent: PPOAgent,
                 teacher: str = "EarliestFinish", seed: int = 0) -> None:
        teachers = {p.name: p for p in default_baselines(seed)}
        if teacher not in teachers:
            raise ValueError(f"Unknown teacher '{teacher}'. Options: {sorted(teachers)}")
        self.env = env
        self.agent = agent
        self.teacher = teachers[teacher]
        self.seed = seed
        self.builder = GraphBuilder(env.topology)

    def _equally_good(self, action: int) -> np.ndarray:
        """All actions as good as the teacher's: for EarliestFinish every feasible
        VM whose predicted finish time ties with the earliest one (identical
        idle VMs are common), otherwise only the teacher's action."""
        env = self.env
        good = np.zeros(env.system.num_vms + 1, bool)
        est = env.estimates
        if self.teacher.name == "EarliestFinish" and action < env.system.num_vms and est is not None:
            ft = np.where(est.feasible, est.finish_time, np.inf)
            good[:-1] = est.feasible & (ft <= ft[action] + 1e-6 * max(1.0, abs(ft[action])))
        good[action] = True
        return good

    def collect(self, episodes: int):
        graphs, actions, returns, targets = [], [], [], []
        gamma = self.agent.config.gamma
        for ep in range(episodes):
            obs, _ = self.env.reset(seed=self.seed * 100_000 + BC_SEED_OFFSET + ep)
            self.teacher.reset()
            ep_rewards = []
            while True:
                action = self.teacher.act(obs, self.env)
                graphs.append(self.builder.build(obs))
                actions.append(action)
                targets.append(self._equally_good(action))
                obs, reward, terminated, truncated, _ = self.env.step(action)
                ep_rewards.append(reward)
                if terminated or truncated:
                    break
            g, ep_returns = 0.0, []
            for r in reversed(ep_rewards):
                g = r + gamma * g
                ep_returns.append(g)
            returns.extend(reversed(ep_returns))
        return graphs, np.asarray(actions), np.asarray(returns, np.float32), targets

    def train(self, episodes: int, epochs: int, log_path: Optional[str] = None,
              imitate: Optional[bool] = None, lr: float = 1e-3) -> Dict[str, float]:
        agent, cfg = self.agent, self.agent.config
        if imitate is None:
            imitate = not agent.model_config.residual_prior
        params = (list(agent.network.parameters()) if imitate else
                  [p for n, p in agent.network.named_parameters()
                   if n.startswith(("encoder.", "value_head."))])
        optimizer = torch.optim.Adam(params, lr=lr, eps=1e-5)
        t0 = time.time()
        graphs, actions, returns, good = self.collect(episodes)
        log = CsvLog(log_path, ["epoch", "loss", "accuracy", "value_loss", "elapsed_s"]) \
            if log_path else None
        dev = agent.device
        ret_all = torch.as_tensor(returns, device=dev)
        nvm_all = torch.as_tensor([g["vm"].num_nodes for g in graphs], device=dev)
        # value loss in units of the return variance, so it does not drown the imitation loss
        ret_var = float(ret_all.var()) + 1e-8
        rng = np.random.default_rng(self.seed)
        stats = {}
        for epoch in range(1, epochs + 1):
            agent.network.train()
            tot = {"loss": 0.0, "accuracy": 0.0, "value_loss": 0.0}
            n = 0
            perm = rng.permutation(len(graphs))
            for start in range(0, len(graphs), cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                batch = Batch.from_data_list([graphs[i] for i in idx]).to(dev)
                t_idx = torch.as_tensor(idx, device=dev)
                logits, values = agent.network(batch)
                v_max = logits.size(-1) - 1
                # target: uniform over the teacher's equally good actions (dense layout)
                target = torch.zeros_like(logits)
                for row, i in enumerate(idx):
                    g = good[i]
                    vms = np.flatnonzero(g[:-1])
                    target[row, torch.as_tensor(vms, device=dev)] = 1.0
                    if g[-1]:
                        target[row, v_max] = 1.0
                target = target / target.sum(-1, keepdim=True)
                log_p = torch.log_softmax(logits, -1)
                ce = -(target * log_p.clamp_min(-1e9)).sum(-1).mean()
                vl = 0.5 * (ret_all[t_idx] - values).pow(2).mean()
                loss = (ce + cfg.value_coef * vl / ret_var) if imitate else vl / ret_var
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()
                tot["loss"] += ce.item()
                tot["value_loss"] += vl.item()
                pick = logits.argmax(-1)
                tot["accuracy"] += float(target.gather(1, pick[:, None]).gt(0).float().mean())
                n += 1
            stats = {k: v / max(n, 1) for k, v in tot.items()}
            row = {"epoch": epoch, **stats, "elapsed_s": round(time.time() - t0, 1)}
            if log:
                log.append(row)
            print(f"[warm start] epoch {epoch}/{epochs} | "
                  + (f"imitation loss={stats['loss']:.4f} | " if imitate else "critic only | ")
                  + f"agreement with teacher={stats['accuracy']:.3f} | "
                  f"value_loss={stats['value_loss']:.3f}", flush=True)
        stats["samples"] = len(graphs)
        stats["imitate"] = imitate
        return stats


class TrainerV2(Trainer):
    """PPO with several environments stepped in parallel.

    ``envs`` are separate environment objects (they may share the system and
    workload). Each PPO update uses ``ppo.rollout_steps`` steps in total,
    ``rollout_steps / len(envs)`` from every environment, with GAE computed per
    environment. Logs, checkpoints, evaluation and early stopping work as in
    :class:`Trainer`; ``bc_log.csv`` records the warm start.

    **Resume:** after every update the full training state is written to
    ``resume.pt`` (model, optimiser, step and episode counters, best
    evaluation, early-stopping counter, episode seeds, reward calibration,
    random-number states). With ``resume=True`` and that file present,
    training continues from the last completed update, so an interrupted run
    loses at most one update. The episodes that were in progress are started
    again from their beginning; the logs continue in the same files.
    """

    RESUME_FILE = "resume.pt"

    def __init__(self, envs: Sequence[MultiCloudOffloadingEnv], agent: PPOAgent,
                 out_dir: str = "runs/exp", eval_env: Optional[MultiCloudOffloadingEnv] = None,
                 eval_episodes: Optional[int] = None, eval_every_updates: Optional[int] = None,
                 seed: int = 0, early_stop_patience: Optional[int] = None,
                 resume: bool = False) -> None:
        envs = list(envs)
        if not envs:
            raise ValueError("TrainerV2 needs at least one environment")
        if len({id(e) for e in envs}) != len(envs):
            raise ValueError("each parallel environment must be a separate object")
        if eval_env is not None and any(eval_env is e for e in envs):
            raise ValueError("eval_env must not be one of the training environments")
        self.resume_path = os.path.join(out_dir, self.RESUME_FILE)
        self._resume_state = None
        if resume and os.path.exists(self.resume_path):
            self._resume_state = torch.load(self.resume_path, map_location="cpu",
                                            weights_only=False)
            self._trim_logs(out_dir, self._resume_state)
        self._append_logs = self._resume_state is not None
        super().__init__(envs[0], agent, out_dir, eval_env=eval_env, eval_episodes=eval_episodes,
                         eval_every_updates=eval_every_updates, seed=seed,
                         early_stop_patience=early_stop_patience)
        self.envs = envs
        self.warm_start_stats: Dict[str, float] = {}

    @property
    def resumed(self) -> bool:
        return self._resume_state is not None

    # ------------------------------------------------------------------ resume
    @staticmethod
    def _trim_logs(out_dir: str, state: Dict) -> None:
        """Drop log rows written after the saved state (the interrupted update)."""
        for name, key, limit in (("train_log.csv", "episode", state["episodes"]),
                                 ("update_log.csv", "update", state["updates"])):
            path = os.path.join(out_dir, name)
            if not os.path.exists(path):
                continue
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            keep = [r for r in rows if r.get(key, "") != "" and float(r[key]) <= limit]
            tmp = path + ".tmp"
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(keep)
            os.replace(tmp, path)

    def _save_state(self, **counters) -> None:
        state = {"network": self.agent.network.state_dict(),
                 "optimizer": self.agent.optimizer.state_dict(),
                 "best_eval": self.best_eval,
                 "stopper": {"best": self.stopper.best, "bad_evals": self.stopper.bad_evals},
                 "recent_rows": self.episode_rows[-10:],
                 "cost_scale": self.envs[0].reward_fn.cost_scale,
                 "agent_rng": self.agent.rng.bit_generator.state,
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 **counters}
        tmp = self.resume_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.resume_path)   # never leaves a half-written file

    def _load_state(self) -> Dict:
        st = self._resume_state
        self.agent.network.load_state_dict(st["network"])
        self.agent.optimizer.load_state_dict(st["optimizer"])
        self.best_eval = st["best_eval"]
        self.stopper.best = st["stopper"]["best"]
        self.stopper.bad_evals = st["stopper"]["bad_evals"]
        self.episode_rows = list(st["recent_rows"])
        self.agent.rng.bit_generator.state = st["agent_rng"]
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(st["cuda_rng"])
            except RuntimeError:
                pass
        for env in self.envs:
            env.reward_fn.cost_scale = st["cost_scale"]
            env._calibrated = True
        return st

    def _set_lr(self, steps: int, total: int) -> None:
        cfg = self.agent.config
        frac = max(0.0, 1.0 - steps / total) if cfg.lr_decay else 1.0
        for group in self.agent.optimizer.param_groups:
            group["lr"] = cfg.learning_rate * frac

    def train(self, total_steps: Optional[int] = None,
              callback: Optional[Callable[[Dict], None]] = None) -> List[Dict]:
        cfg = self.agent.config
        total_steps = total_steps or cfg.total_steps
        envs, N = self.envs, len(self.envs)

        steps, updates, episodes, elapsed0 = 0, 0, 0, 0.0
        if self.resumed:
            st = self._load_state()
            seeds = list(st["seeds"])
            steps, updates, episodes, elapsed0 = (st["steps"], st["updates"], st["episodes"],
                                                  st["elapsed_s"])
            if len(seeds) != N:
                raise ValueError(f"resume state has {len(seeds)} environments, not {N}")
            obs = [env.reset(seed=seeds[i])[0] for i, env in enumerate(envs)]
            print(f"[resume] continuing from update {updates}, step {steps:,} "
                  f"(best eval_return so far {self.best_eval:.3f})", flush=True)
        else:
            # first reset calibrates the reward; all environments then share it
            seeds = [self.seed * 100_000 + i * 10_000 for i in range(N)]
            obs = [envs[0].reset(seed=seeds[0])[0]]
            share_calibration(envs)   # the evaluation env calibrates itself, as in V1
            obs += [envs[i].reset(seed=seeds[i])[0] for i in range(1, N)]

        if cfg.bc_episodes > 0 and not self.resumed:
            bc_env = MultiCloudOffloadingEnv(envs[0].config, system=envs[0].system,
                                             workload=envs[0].workload)
            share_calibration([envs[0], bc_env])
            what = ("critic on" if self.agent.model_config.residual_prior else "imitating")
            print(f"[warm start] {what} {cfg.bc_teacher} on {cfg.bc_episodes} episodes",
                  flush=True)
            self.warm_start_stats = BehaviourCloning(bc_env, self.agent, cfg.bc_teacher,
                                                     self.seed).train(
                cfg.bc_episodes, cfg.bc_epochs, os.path.join(self.out_dir, "bc_log.csv"))
            if self.eval_env is not None:
                log = {"update": 0, "step": 0, "episodes": 0, "elapsed_s": 0.0,
                       **self._evaluate()}
                self.best_eval = log["eval_return"]
                self.agent.save(self.best_path)
                self.stopper.update(log["eval_return"])
                log["best_eval_return"] = self.best_eval
                self.update_log.append(log)
                self._print(log)

            self._save_state(seeds=seeds, steps=0, updates=0, episodes=0, elapsed_s=0.0)

        graphs = [self.builder.build(o) for o in obs]
        per_env = max(1, cfg.rollout_steps // N)
        t0 = time.time() - elapsed0
        while steps < total_steps:
            buffers = [RolloutBuffer() for _ in range(N)]
            for _ in range(per_env):
                actions, log_probs, values = self.agent.act_batch(graphs)
                for i, env in enumerate(envs):
                    o, reward, terminated, truncated, info = env.step(actions[i])
                    done = terminated or truncated
                    buffers[i].add(graphs[i], actions[i], log_probs[i], values[i], reward, done)
                    if done:
                        episodes += 1
                        row = {"episode": episodes, "step": steps + i + 1,
                               "return": info["episode_return"], **info["metrics"]}
                        self.episode_rows.append(row)
                        self.train_log.append(row)
                        if callback:
                            callback(row)
                        seeds[i] += 1
                        o, _ = env.reset(seed=seeds[i])
                    graphs[i] = self.builder.build(o)
                steps += N
                if steps >= total_steps:
                    break
            last = self.agent.values(graphs)
            merged = RolloutBuffer()
            advantages, returns = [], []
            for i, buf in enumerate(buffers):
                if not len(buf):
                    continue
                buf.compute_returns(0.0 if buf.dones[-1] else last[i], cfg.gamma, cfg.gae_lambda)
                merged.graphs += buf.graphs
                merged.actions += buf.actions
                merged.log_probs += buf.log_probs
                merged.values += buf.values
                merged.rewards += buf.rewards
                merged.dones += buf.dones
                advantages.append(buf.advantages)
                returns.append(buf.returns)
            merged.advantages = np.concatenate(advantages)
            merged.returns = np.concatenate(returns)
            self._set_lr(steps, total_steps)
            stats = self.agent.update(merged)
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
                if log["eval_return"] > self.best_eval:
                    self.best_eval = log["eval_return"]
                    self.agent.save(self.best_path)
                self.stopper.update(log["eval_return"])
                log["best_eval_return"] = self.best_eval
            self.steps_done = steps
            self.update_log.append(log)
            self._print(log)
            self.agent.save(os.path.join(self.out_dir, "last.pt"))
            # seeds of the episodes in progress: they restart from the beginning on resume
            self._save_state(seeds=seeds, steps=steps, updates=updates, episodes=episodes,
                             elapsed_s=round(time.time() - t0, 1))
            if self.stopper.should_stop:
                self.stopped_early = True
                print(f"Early stopping: no improvement of more than "
                      f"{100 * cfg.early_stop_min_delta:.1f}% in {self.stopper.patience} "
                      f"evaluations. Best eval_return = {self.best_eval:.3f}", flush=True)
                break
        self.steps_done = steps
        if os.path.exists(self.best_path) and self.eval_env is not None:
            best = PPOAgent.load(self.best_path, device=str(self.agent.device))
            self.agent.network.load_state_dict(best.network.state_dict())
        else:
            self.agent.save(self.best_path)
        if os.path.exists(self.resume_path):
            os.remove(self.resume_path)        # finished: nothing left to resume
        return self.episode_rows
