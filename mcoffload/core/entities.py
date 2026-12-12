"""Domain entities of the multicloud system: tasks, virtual machines and clouds.

These classes hold *static* descriptions and per-task bookkeeping only.
The discrete-event dynamics (queues, running tasks) live in
:mod:`mcoffload.simulation.simulator`, so the entities stay easy to test,
serialise and reuse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, List, Optional


class TaskStatus(str, Enum):
    """Life-cycle states of a task."""

    PENDING = "pending"        # created, not yet arrived / decided
    IN_TRANSIT = "in_transit"  # input data travelling to the target cloud
    QUEUED = "queued"          # waiting in the VM's ready queue
    RUNNING = "running"
    COMPLETED = "completed"
    REJECTED = "rejected"


@dataclass
class Task:
    """A real-time task that must be placed on a virtual machine.

    Attributes:
        task_id: Unique identifier.
        arrival_time: Time (s) at which the task reaches its source cloud.
        source_cloud: Index of the cloud where the task is submitted.
        required_services: Service ids the hosting VM must provide.
        required_os: Operating-system id the VM must run, or ``None`` if any.
        cpu_work: Run time (s) on one core of the *reference* machine
            (speed 1.0). Actual run time on a VM is ``cpu_work / vm.cpu_speed``.
        memory_gb: Memory the task needs while running.
        disk_gb: Disk space the task needs while running.
        data_size_mb: Input data to move if the task is offloaded to another cloud.
        priority: Integer priority; larger means more important.
        deadline: Absolute deadline (s).
    """

    task_id: int
    arrival_time: float
    source_cloud: int
    required_services: FrozenSet[int]
    required_os: Optional[int]
    cpu_work: float
    memory_gb: float
    disk_gb: float
    data_size_mb: float
    priority: int
    deadline: float = float("inf")

    # ---- runtime bookkeeping (filled in by the simulator) ----
    status: TaskStatus = field(default=TaskStatus.PENDING, compare=False)
    assigned_vm: Optional[int] = field(default=None, compare=False)
    start_time: Optional[float] = field(default=None, compare=False)
    finish_time: Optional[float] = field(default=None, compare=False)

    @property
    def relative_deadline(self) -> float:
        """Time budget between arrival and deadline (s)."""
        return self.deadline - self.arrival_time

    @property
    def response_time(self) -> Optional[float]:
        """Arrival-to-completion time, or ``None`` if not finished."""
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def deadline_met(self) -> bool:
        return self.finish_time is not None and self.finish_time <= self.deadline + 1e-9

    def reset_runtime_state(self) -> None:
        """Clear simulator bookkeeping so the task can be replayed."""
        self.status = TaskStatus.PENDING
        self.assigned_vm = None
        self.start_time = None
        self.finish_time = None


@dataclass
class VirtualMachine:
    """A virtual machine offered by one cloud.

    Attributes:
        vm_id: Global index of the VM across all clouds (0..V-1).
        cloud_id: Index of the owning cloud.
        type_name: Instance type (e.g. ``"m.large"``).
        os_id: Operating system the VM runs.
        services: Services installed on the VM.
        vcpus: Number of cores; tasks run in parallel up to this number.
        cpu_speed: Per-core speed relative to the reference machine.
        memory_gb: Total memory.
        disk_gb: Total disk space.
        price_per_hour: Price of the whole VM per hour of use.
    """

    vm_id: int
    cloud_id: int
    type_name: str
    os_id: int
    services: FrozenSet[int]
    vcpus: int
    cpu_speed: float
    memory_gb: float
    disk_gb: float
    price_per_hour: float

    def can_host(self, task: Task) -> bool:
        """Static feasibility: services, operating system and capacity."""
        if not task.required_services.issubset(self.services):
            return False
        if task.required_os is not None and task.required_os != self.os_id:
            return False
        return task.memory_gb <= self.memory_gb and task.disk_gb <= self.disk_gb

    def execution_time(self, task: Task) -> float:
        """Run time (s) of ``task`` on one core of this VM."""
        return task.cpu_work / self.cpu_speed

    @property
    def price_per_core_second(self) -> float:
        return self.price_per_hour / 3600.0 / self.vcpus

    def execution_cost(self, task: Task) -> float:
        """Cost of the core-time the task occupies on this VM."""
        return self.execution_time(task) * self.price_per_core_second


@dataclass
class Cloud:
    """A cloud provider region that owns a set of VMs."""

    cloud_id: int
    name: str
    region: str
    latitude: float
    longitude: float
    egress_price_per_gb: float
    vms: List[VirtualMachine] = field(default_factory=list)

    @property
    def total_capacity(self) -> float:
        """Sum of core speeds (reference-cores) in this cloud."""
        return sum(vm.vcpus * vm.cpu_speed for vm in self.vms)
