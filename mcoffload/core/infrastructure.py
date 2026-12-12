"""Building the multicloud system (clouds, VMs, network) from a configuration."""
from __future__ import annotations

import warnings
from typing import List, Sequence

import numpy as np

from ..config import InfrastructureConfig
from .entities import Cloud, Task, VirtualMachine
from .network import NetworkModel


class MultiCloudSystem:
    """The static multicloud system: clouds, their VMs and the network.

    VMs are numbered globally (``vm_id`` 0..V-1) so that a scheduling action
    can simply be a VM index.
    """

    def __init__(self, clouds: Sequence[Cloud], network: NetworkModel,
                 num_services: int, num_os: int) -> None:
        self.clouds: List[Cloud] = list(clouds)
        self.network = network
        self.num_services = num_services
        self.num_os = num_os
        self.vms: List[VirtualMachine] = [vm for c in self.clouds for vm in c.vms]
        for expected, vm in enumerate(self.vms):
            if vm.vm_id != expected:
                raise ValueError("VM ids must be 0..V-1 in cloud order")
        self.vm_cloud = np.array([vm.cloud_id for vm in self.vms], dtype=np.int64)

    # ------------------------------------------------------------------ properties
    @property
    def num_clouds(self) -> int:
        return len(self.clouds)

    @property
    def num_vms(self) -> int:
        return len(self.vms)

    @property
    def total_capacity(self) -> float:
        """Total reference-cores available (sum of vcpus * speed)."""
        return sum(c.total_capacity for c in self.clouds)

    @property
    def max_vcpus(self) -> int:
        return max(vm.vcpus for vm in self.vms)

    @property
    def max_memory_gb(self) -> float:
        return max(vm.memory_gb for vm in self.vms)

    @property
    def max_disk_gb(self) -> float:
        return max(vm.disk_gb for vm in self.vms)

    @property
    def max_price_per_core_second(self) -> float:
        return max(vm.price_per_core_second for vm in self.vms)

    # ------------------------------------------------------------------ queries
    def feasibility_mask(self, task: Task) -> np.ndarray:
        """Boolean ``[V]`` array: which VMs can host ``task``."""
        return np.array([vm.can_host(task) for vm in self.vms], dtype=bool)

    def estimated_cost(self, task: Task, vm: VirtualMachine) -> float:
        """Execution cost plus egress cost of running ``task`` on ``vm``."""
        return vm.execution_cost(task) + self.network.task_egress_cost(task, vm.cloud_id)

    def describe(self) -> str:
        lines = [f"MultiCloudSystem: {self.num_clouds} clouds, {self.num_vms} VMs, "
                 f"{self.num_services} services, {self.num_os} operating systems"]
        for c in self.clouds:
            lines.append(f"  [{c.cloud_id}] {c.name:<22} {len(c.vms):>3} VMs, "
                         f"capacity {c.total_capacity:6.1f} ref-cores, "
                         f"egress ${c.egress_price_per_gb:.3f}/GB")
        return "\n".join(lines)


class InfrastructureBuilder:
    """Creates a :class:`MultiCloudSystem` from an :class:`InfrastructureConfig`."""

    def __init__(self, config: InfrastructureConfig) -> None:
        self.config = config

    def build(self, rng: np.random.Generator) -> MultiCloudSystem:
        cfg = self.config
        clouds: List[Cloud] = []
        vm_id = 0
        for cloud_id, cc in enumerate(cfg.clouds):
            cloud = Cloud(cloud_id, cc.name, cc.region, cc.latitude, cc.longitude,
                          cc.egress_price_per_gb)
            catalogue = [vt for vt in cfg.vm_types if vt.provider == cc.provider] or cfg.vm_types
            for _ in range(cc.vms):
                vt = catalogue[rng.integers(len(catalogue))]
                lo, hi = cfg.services_per_vm
                k = int(rng.integers(lo, hi + 1))
                services = frozenset(rng.choice(cfg.num_services, size=min(k, cfg.num_services),
                                                replace=False).tolist())
                cloud.vms.append(VirtualMachine(
                    vm_id=vm_id, cloud_id=cloud_id, type_name=vt.name,
                    os_id=int(rng.integers(cfg.num_os)), services=services,
                    vcpus=vt.vcpus, cpu_speed=vt.cpu_speed, memory_gb=vt.memory_gb,
                    disk_gb=vt.disk_gb, price_per_hour=vt.price_per_hour * cc.price_multiplier))
                vm_id += 1
            clouds.append(cloud)

        self._ensure_coverage(clouds, rng)

        if cfg.latency_csv:
            network = NetworkModel.from_csv(cfg.latency_csv, clouds, cfg.bandwidth_csv,
                                            default_bandwidth_mbps=cfg.inter_bandwidth_mbps)
        else:
            warnings.warn("infrastructure.latency_csv is not set: latency is ESTIMATED from "
                          "distance. Use a measured matrix for reported results.",
                          stacklevel=2)
            network = NetworkModel.from_coordinates(
                clouds, inter_bandwidth_mbps=cfg.inter_bandwidth_mbps)
        return MultiCloudSystem(clouds, network, cfg.num_services, cfg.num_os)

    def _ensure_coverage(self, clouds: List[Cloud], rng: np.random.Generator) -> None:
        """Make every service available on at least ``min_vms_per_service`` VMs
        and every operating system on at least one VM."""
        cfg = self.config
        vms = [vm for c in clouds for vm in c.vms]
        for s in range(cfg.num_services):
            holders = [vm for vm in vms if s in vm.services]
            missing = max(0, min(cfg.min_vms_per_service, len(vms)) - len(holders))
            candidates = [vm for vm in vms if s not in vm.services]
            for vm in rng.permutation(np.array(candidates, dtype=object))[:missing]:
                vm.services = frozenset(vm.services | {s})
        for os_id in range(cfg.num_os):
            counts = np.bincount([vm.os_id for vm in vms], minlength=cfg.num_os)
            if counts[os_id] > 0:
                continue
            # take a VM whose current OS is shared with others, so no OS disappears
            donors = [vm for vm in vms if counts[vm.os_id] > 1]
            if donors:
                donors[int(rng.integers(len(donors)))].os_id = os_id
