"""Proximal Policy Optimisation for graph observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch_geometric.data import Batch, HeteroData

from ..config import ModelConfig, PPOConfig
from .base import SchedulingPolicy
from .gat_network import GATActorCritic


def env_to_dense_action(action: torch.Tensor, num_vms: torch.Tensor, v_max: int) -> torch.Tensor:
    """Env action (reject = num_vms of that graph) -> padded logits index (reject = v_max)."""
    return torch.where(action >= num_vms, torch.full_like(action, v_max), action)


def dense_to_env_action(index: torch.Tensor, num_vms: torch.Tensor, v_max: int) -> torch.Tensor:
    return torch.where(index == v_max, num_vms, index)


@dataclass
class RolloutBuffer:
    """Stores one rollout of graph observations and computes GAE returns."""

    graphs: List[HeteroData] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    advantages: Optional[np.ndarray] = None
    returns: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, graph: HeteroData, action: int, log_prob: float, value: float,
            reward: float, done: bool) -> None:
        self.graphs.append(graph)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_returns(self, last_value: float, gamma: float, lam: float) -> None:
        n = len(self)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else self.values[t + 1]
            non_terminal = 0.0 if self.dones[t] else 1.0
            delta = self.rewards[t] + gamma * next_value * non_terminal - self.values[t]
            gae = delta + gamma * lam * non_terminal * gae
            adv[t] = gae
        self.advantages = adv
        self.returns = adv + np.asarray(self.values, dtype=np.float32)

    def minibatches(self, size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
        idx = rng.permutation(len(self))
        for start in range(0, len(idx), size):
            yield idx[start:start + size]

    def clear(self) -> None:
        self.__init__()


class PPOAgent:
    """Actor-critic agent trained with clipped PPO."""

    def __init__(self, dims: Dict[str, int], model_config: ModelConfig,
                 ppo_config: PPOConfig, device: Optional[str] = None, seed: int = 0) -> None:
        self.dims = dims
        self.model_config = model_config
        self.config = ppo_config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.network = GATActorCritic(dims, model_config).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(),
                                          lr=ppo_config.learning_rate, eps=1e-5)

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, graph: HeteroData, deterministic: bool = False) -> Tuple[int, float, float]:
        """Return (env action, log-probability, value) for one graph."""
        self.network.eval()
        batch = Batch.from_data_list([graph]).to(self.device)
        logits, value = self.network(batch)
        dist = Categorical(logits=logits)
        index = logits.argmax(-1) if deterministic else dist.sample()
        v_max = logits.size(-1) - 1
        num_vms = torch.tensor([graph["vm"].num_nodes], device=self.device)
        action = dense_to_env_action(index, num_vms, v_max)
        return int(action.item()), float(dist.log_prob(index).item()), float(value.item())

    @torch.no_grad()
    def act_batch(self, graphs: List[HeteroData], deterministic: bool = False
                  ) -> Tuple[List[int], List[float], List[float]]:
        """:meth:`act` for several graphs with one forward pass (parallel envs)."""
        self.network.eval()
        batch = Batch.from_data_list(graphs).to(self.device)
        logits, value = self.network(batch)
        dist = Categorical(logits=logits)
        index = logits.argmax(-1) if deterministic else dist.sample()
        v_max = logits.size(-1) - 1
        num_vms = torch.tensor([g["vm"].num_nodes for g in graphs], device=self.device)
        action = dense_to_env_action(index, num_vms, v_max)
        return (action.tolist(), dist.log_prob(index).tolist(), value.tolist())

    @torch.no_grad()
    def values(self, graphs: List[HeteroData]) -> List[float]:
        self.network.eval()
        _, value = self.network(Batch.from_data_list(graphs).to(self.device))
        return value.tolist()

    @torch.no_grad()
    def value(self, graph: HeteroData) -> float:
        self.network.eval()
        _, value = self.network(Batch.from_data_list([graph]).to(self.device))
        return float(value.item())

    # ------------------------------------------------------------------ learning
    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        cfg = self.config
        self.network.train()
        adv_all = torch.as_tensor(buffer.advantages, device=self.device)
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        ret_all = torch.as_tensor(buffer.returns, device=self.device)
        old_lp_all = torch.as_tensor(buffer.log_probs, device=self.device, dtype=torch.float32)
        act_all = torch.as_tensor(buffer.actions, device=self.device)
        nvm_all = torch.as_tensor([g["vm"].num_nodes for g in buffer.graphs], device=self.device)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_fraction": 0.0}
        n_updates = 0
        for _ in range(cfg.epochs):
            for idx in buffer.minibatches(cfg.minibatch_size, self.rng):
                batch = Batch.from_data_list([buffer.graphs[i] for i in idx]).to(self.device)
                t_idx = torch.as_tensor(idx, device=self.device)
                logits, values = self.network(batch)
                v_max = logits.size(-1) - 1
                dense_act = env_to_dense_action(act_all[t_idx], nvm_all[t_idx], v_max)
                dist = Categorical(logits=logits)
                log_prob = dist.log_prob(dense_act)
                ratio = torch.exp(log_prob - old_lp_all[t_idx])
                adv = adv_all[t_idx]
                pg_loss = -torch.min(ratio * adv,
                                     ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range) * adv).mean()
                value_loss = 0.5 * (ret_all[t_idx] - values).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    log_ratio = log_prob - old_lp_all[t_idx]
                    stats["approx_kl"] += float(((ratio - 1) - log_ratio).mean())
                    stats["clip_fraction"] += float(((ratio - 1).abs() > cfg.clip_range)
                                                    .float().mean())
                stats["policy_loss"] += pg_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                n_updates += 1
        return {k: v / max(n_updates, 1) for k, v in stats.items()}

    # ------------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        torch.save({"network": self.network.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "dims": self.dims,
                    "model_config": self.model_config.__dict__,
                    "ppo_config": self.config.__dict__}, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "PPOAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ckpt["dims"], ModelConfig(**ckpt["model_config"]),
                    PPOConfig(**ckpt["ppo_config"]), device=device)
        agent.network.load_state_dict(ckpt["network"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        return agent


class GATPolicy(SchedulingPolicy):
    """Wraps a trained :class:`PPOAgent` as a :class:`SchedulingPolicy`."""

    def __init__(self, agent: PPOAgent, deterministic: bool = True, name: str = None) -> None:
        self.agent = agent
        self.deterministic = deterministic
        mc = agent.model_config
        self.name = name or ({"gat": "GAT-PPO", "gat1": "GATv1-PPO",
                              "mlp": "MLP-PPO"}.get(mc.encoder, "PPO")
                             + ("-v2" if mc.queue_nodes or mc.residual_prior else ""))
        self._builder = None
        self._topology = None

    def act(self, obs, env) -> int:
        if self._topology is not env.topology:
            from ..env.graph import GraphBuilder
            self._builder, self._topology = GraphBuilder(env.topology), env.topology
        mc = self.agent.model_config
        if mc.queue_nodes and "job" not in obs:
            # A V2 model in an environment built without queue nodes (e.g. a V1
            # config): compute them here, so V1 and V2 policies can be compared
            # on exactly the same episodes.
            obs = dict(obs)
            if env.current_task is None or env.estimates is None:
                obs["job"] = np.zeros((0, env.encoder.job_dim), np.float32)
                obs["job_vm"] = np.zeros(0, np.int64)
            else:
                obs["job"], obs["job_vm"] = env.encoder.encode_jobs(
                    env.simulator, env.current_task, env.estimates, mc.max_jobs_per_vm)
        elif not mc.queue_nodes and "job" in obs:
            obs = {k: v for k, v in obs.items() if k not in ("job", "job_vm")}
        action, _, _ = self.agent.act(self._builder.build(obs), self.deterministic)
        return action
