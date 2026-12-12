"""Turns simulator state into fixed-width numeric features.

Node features
    task  : size, memory, disk, data, deadline budget, priority, services, OS
    vm    : capacity, speed, price, load, queue, expected wait, services, OS
    cloud : egress price, is-source flag, latency from source, load, size
Edge features
    task->vm  : run / transfer / wait time and slack relative to the deadline,
                normalised cost and egress, same-cloud flag, feasibility
    cloud->cloud : normalised RTT and egress price of the sending cloud

The feature *widths* depend only on the number of services, operating
systems and priorities, not on how many clouds or VMs there are, so one
trained model can run on systems of different sizes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..core.entities import Task
from ..core.infrastructure import MultiCloudSystem
from ..simulation.simulator import Estimates, MultiCloudSimulator


@dataclass(frozen=True)
class Topology:
    """Static graph structure of a system."""

    vm_cloud: np.ndarray        # [V] cloud index of each VM
    link_index: np.ndarray      # [2, C*(C-1)] directed cloud->cloud pairs
    link_attr: np.ndarray       # [C*(C-1), LINK_DIM]

    @property
    def num_vms(self) -> int:
        return int(self.vm_cloud.shape[0])

    @property
    def num_clouds(self) -> int:
        return int(self.vm_cloud.max()) + 1 if self.vm_cloud.size else 0


class FeatureEncoder:
    """Encodes one decision point (current task + system state) as arrays."""

    LINK_DIM = 2
    PAIR_DIM = 8
    CLOUD_DIM = 5

    def __init__(self, system: MultiCloudSystem, num_priorities: int,
                 reference_work: float = 40.0, reference_data_mb: float = 50.0,
                 max_rtt_ms: float = 400.0, max_egress_per_gb: float = 0.2,
                 max_price_per_core_second: float = 2e-4, max_vcpus: int = 16,
                 max_memory_gb: float = 128.0, max_disk_gb: float = 500.0,
                 max_vms_per_cloud: int = 32) -> None:
        self.system = system
        self.P = num_priorities
        self.S = system.num_services
        self.O = system.num_os
        self.ref_work = reference_work
        self.ref_data = reference_data_mb
        # Fixed normalisers (not taken from the system) keep features comparable
        # across systems of different sizes.
        self.max_rtt = max_rtt_ms
        self.max_egress = max_egress_per_gb
        self.max_price = max_price_per_core_second
        self.max_vcpus = max_vcpus
        self.max_mem = max_memory_gb
        self.max_disk = max_disk_gb
        self.max_vms_per_cloud = max_vms_per_cloud
        self._vm_static = self._encode_vm_static()
        self.topology = self._build_topology()

    # ------------------------------------------------------------------ dims
    @property
    def task_dim(self) -> int:
        return 5 + self.P + self.S + self.O + 1

    @property
    def vm_dim(self) -> int:
        return 9 + self.S + self.O

    @property
    def dims(self) -> Dict[str, int]:
        return {"task": self.task_dim, "vm": self.vm_dim, "cloud": self.CLOUD_DIM,
                "pair": self.PAIR_DIM, "link": self.LINK_DIM}

    # ------------------------------------------------------------------ static parts
    def _encode_vm_static(self) -> np.ndarray:
        rows = []
        for vm in self.system.vms:
            services = np.zeros(self.S)
            services[list(vm.services)] = 1.0
            os_hot = np.zeros(self.O)
            os_hot[vm.os_id] = 1.0
            rows.append(np.concatenate([
                [vm.vcpus / self.max_vcpus, vm.cpu_speed / 2.0, vm.memory_gb / self.max_mem,
                 vm.disk_gb / self.max_disk, vm.price_per_core_second / self.max_price],
                services, os_hot]))
        return np.asarray(rows, dtype=np.float32)

    def _build_topology(self) -> Topology:
        net, C = self.system.network, self.system.num_clouds
        src, dst, attr = [], [], []
        for i in range(C):
            for j in range(C):
                if i != j:
                    src.append(i)
                    dst.append(j)
                    attr.append([net.rtt_ms[i, j] / self.max_rtt,
                                 net.egress_price_per_gb[i] / self.max_egress])
        return Topology(
            vm_cloud=self.system.vm_cloud.copy(),
            link_index=np.array([src, dst], dtype=np.int64).reshape(2, -1),
            link_attr=np.array(attr, dtype=np.float32).reshape(-1, self.LINK_DIM))

    # ------------------------------------------------------------------ dynamic parts
    def encode_task(self, task: Task) -> np.ndarray:
        prio = np.zeros(self.P)
        prio[min(task.priority, self.P - 1)] = 1.0
        services = np.zeros(self.S)
        services[list(task.required_services)] = 1.0
        os_hot = np.zeros(self.O + 1)
        os_hot[self.O if task.required_os is None else task.required_os] = 1.0
        return np.concatenate([
            [np.log1p(task.cpu_work / self.ref_work), task.memory_gb / self.max_mem,
             task.disk_gb / self.max_disk, np.log1p(task.data_size_mb / self.ref_data),
             np.log1p(task.relative_deadline / self.ref_work)],
            prio, services, os_hot]).astype(np.float32)

    def encode(self, sim: MultiCloudSimulator, task: Task, est: Estimates,
               cost_scale: float) -> Dict[str, np.ndarray]:
        V = self.system.num_vms
        dyn = np.zeros((V, 4), dtype=np.float32)
        for i, rt in enumerate(sim.vms):
            dyn[i] = [rt.utilization, np.log1p(rt.queue_length),
                      np.log1p(rt.estimated_wait(task.priority) / self.ref_work),
                      rt.free_memory_fraction]
        st = self._vm_static
        vm_feat = np.concatenate([st[:, :5], dyn, st[:, 5:]], axis=1)

        net, src = self.system.network, task.source_cloud
        util = np.array([rt.utilization for rt in sim.vms])
        cloud_feat = np.zeros((self.system.num_clouds, self.CLOUD_DIM), dtype=np.float32)
        for c in self.system.clouds:
            mask = self.system.vm_cloud == c.cloud_id
            cloud_feat[c.cloud_id] = [
                net.egress_price_per_gb[c.cloud_id] / self.max_egress,
                float(c.cloud_id == src),
                net.rtt_ms[src, c.cloud_id] / self.max_rtt,
                float(util[mask].mean()) if mask.any() else 0.0,
                mask.sum() / self.max_vms_per_cloud]

        rel = max(task.relative_deadline, 1e-6)
        slack = (task.deadline - est.finish_time) / rel
        pair = np.stack([
            np.clip(est.execution_time / rel, 0, 10),
            np.clip(est.transfer_time / rel, 0, 10),
            np.clip(est.wait_time / rel, 0, 10),
            np.clip(slack, -5, 5),
            np.clip(est.execution_cost / cost_scale, 0, 20),
            np.clip(est.egress_cost / cost_scale, 0, 20),
            (self.system.vm_cloud == src).astype(np.float64),
            est.feasible.astype(np.float64)], axis=1).astype(np.float32)

        mask = np.concatenate([est.feasible, [True]]).astype(np.int8)
        return {"task": self.encode_task(task)[None, :], "vm": vm_feat.astype(np.float32),
                "cloud": cloud_feat, "pair": pair, "action_mask": mask}

    def empty_observation(self) -> Dict[str, np.ndarray]:
        V, C = self.system.num_vms, self.system.num_clouds
        mask = np.zeros(V + 1, dtype=np.int8)
        mask[-1] = 1
        return {"task": np.zeros((1, self.task_dim), np.float32),
                "vm": np.zeros((V, self.vm_dim), np.float32),
                "cloud": np.zeros((C, self.CLOUD_DIM), np.float32),
                "pair": np.zeros((V, self.PAIR_DIM), np.float32),
                "action_mask": mask}
