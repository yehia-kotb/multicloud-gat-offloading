"""Gymnasium environment: offload each arriving task to a VM (or reject it)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import ExperimentConfig
from ..core.infrastructure import InfrastructureBuilder, MultiCloudSystem
from ..simulation.reward import RewardFunction
from ..simulation.simulator import Estimates, MultiCloudSimulator
from ..workload import WorkloadFactory, WorkloadSource
from .features import FeatureEncoder, Topology


class MultiCloudOffloadingEnv(gym.Env):
    """One step = one scheduling decision for the next arriving task.

    Action: integer in ``[0, V]``. ``a < V`` places the task on VM ``a``;
    ``a == V`` rejects it. Infeasible VMs are flagged in
    ``obs["action_mask"]``; choosing one counts as a rejection.

    Reward: the sum of rewards of tasks that *completed* (or were
    rejected) since the previous step, so rewards arrive when the true
    outcome is known. At the end of the episode the simulation runs until
    all placed tasks finish and their rewards are added to the last step.

    Observation: a dict of arrays (see :class:`FeatureEncoder`); turn it
    into a graph with :class:`mcoffload.env.graph.GraphBuilder`. With
    ``config.model.queue_nodes`` (V2) it also holds ``job`` (variable number
    of rows, not part of ``observation_space``) and ``job_vm``.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: ExperimentConfig,
                 system: Optional[MultiCloudSystem] = None,
                 workload: Optional[WorkloadSource] = None,
                 system_seed: Optional[int] = None) -> None:
        super().__init__()
        self.config = config
        seed = config.system_seed if system_seed is None else system_seed
        self.system = system or InfrastructureBuilder(config.infrastructure).build(
            np.random.default_rng(seed))
        self.workload = workload or WorkloadFactory.create(config)
        self.reward_fn = RewardFunction(config.reward)
        self.simulator = MultiCloudSimulator(self.system, self.reward_fn,
                                             config.workload.num_priorities)
        self.encoder = FeatureEncoder(self.system, config.workload.num_priorities,
                                      reference_work=config.workload.mean_cpu_work,
                                      reference_data_mb=config.workload.mean_data_size_mb,
                                      queue_nodes=config.model.queue_nodes,
                                      max_jobs_per_vm=config.model.max_jobs_per_vm)
        self._calibrated = False
        self._estimates: Optional[Estimates] = None
        self._episode_return = 0.0

        V, C, d = self.system.num_vms, self.system.num_clouds, self.encoder.dims
        box = lambda *shape: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
        self.observation_space = spaces.Dict({
            "task": box(1, d["task"]), "vm": box(V, d["vm"]), "cloud": box(C, d["cloud"]),
            "pair": box(V, d["pair"]), "action_mask": spaces.MultiBinary(V + 1)})
        self.action_space = spaces.Discrete(V + 1)

    # ------------------------------------------------------------------ helpers
    @property
    def topology(self) -> Topology:
        return self.encoder.topology

    @property
    def reject_action(self) -> int:
        return self.system.num_vms

    @property
    def estimates(self) -> Optional[Estimates]:
        """Predictions for the task currently waiting (used by heuristics)."""
        return self._estimates

    @property
    def current_task(self):
        return self.simulator.current_task

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions (name used by sb3-contrib)."""
        if self._estimates is None:
            m = np.zeros(self.system.num_vms + 1, bool)
            m[-1] = True
            return m
        return np.concatenate([self._estimates.feasible, [True]])

    def _observe(self) -> Dict[str, np.ndarray]:
        task = self.simulator.advance_to_next_decision()
        if task is None:
            self._estimates = None
            return self.encoder.empty_observation()
        self._estimates = self.simulator.estimates(task)
        return self.encoder.encode(self.simulator, task, self._estimates,
                                   self.reward_fn.cost_scale)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, np.ndarray], Dict]:
        super().reset(seed=seed)
        tasks = self.workload.generate(self.system, self.np_random)
        if not self._calibrated:
            self.reward_fn.calibrate(self.system, tasks)
            self._calibrated = True
        self.simulator.reset(tasks)
        self._episode_return = 0.0
        return self._observe(), {"num_tasks": len(tasks)}

    def step(self, action: int):
        action = int(action)
        vm_id = None if action >= self.system.num_vms else action
        if vm_id is not None and not self._estimates.feasible[vm_id]:
            vm_id = None  # invalid choice is treated as a rejection
        reward = self.simulator.decide(vm_id)
        terminated = self.simulator.done
        if terminated:
            self.simulator.finish()
        else:
            obs = self._observe()
        reward += self.simulator.pop_reward()
        self._episode_return += reward
        info: Dict[str, Any] = {}
        if terminated:
            obs = self.encoder.empty_observation()
            self._estimates = None
            info["metrics"] = self.simulator.metrics.summary()
            info["episode_return"] = self._episode_return
        return obs, float(reward), terminated, False, info
