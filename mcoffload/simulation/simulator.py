"""Discrete-event simulator of the multicloud system, built on SimPy.

Every VM has ``vcpus`` cores served from a *priority* ready queue
(non-preemptive: a waiting task with higher priority starts first when a
core frees up), plus memory and disk pools that a running task holds.

The simulator is driven one decision at a time, which is what a
reinforcement-learning environment needs::

    sim.reset(tasks)
    while (task := sim.advance_to_next_decision()) is not None:
        sim.decide(vm_id_or_None)       # None = reject
    sim.finish()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import simpy

from ..core.entities import Task, TaskStatus, VirtualMachine
from ..core.infrastructure import MultiCloudSystem
from .metrics import MetricsCollector, TaskOutcome


def to_mb(gb: float) -> int:
    """Gigabytes to whole megabytes (rounded down, so a task never exceeds its VM)."""
    return int(np.floor(gb * 1024 + 1e-9))


class VMRuntime:
    """Live state of one VM inside the simulation."""

    def __init__(self, env: simpy.Environment, vm: VirtualMachine) -> None:
        self.env = env
        self.vm = vm
        self.cores = simpy.PriorityResource(env, capacity=vm.vcpus)
        # Integer megabytes avoid floating-point drift in the SimPy containers.
        self.memory = simpy.Container(env, capacity=to_mb(vm.memory_gb), init=to_mb(vm.memory_gb))
        self.disk = simpy.Container(env, capacity=to_mb(vm.disk_gb), init=to_mb(vm.disk_gb))
        self.running: Dict[int, float] = {}               # task_id -> expected end time
        self.pending: Dict[int, Tuple[int, float]] = {}   # task_id -> (priority, exec time)
        self.assigned: Dict[int, Task] = {}               # placed here and not finished (V2 queue nodes)
        self.busy_time = 0.0

    # ------------------------------------------------------------------ state queries
    @property
    def queue_length(self) -> int:
        """Tasks assigned here that have not started (in transit or queued)."""
        return len(self.pending)

    @property
    def utilization(self) -> float:
        return len(self.running) / self.vm.vcpus

    @property
    def free_memory_fraction(self) -> float:
        return self.memory.level / self.memory.capacity

    def remaining_running_work(self) -> float:
        now = self.env.now
        return sum(max(0.0, end - now) for end in self.running.values())

    def estimated_wait(self, priority: int) -> float:
        """Rough wait before a new task of ``priority`` gets a core.

        Counts running tasks plus pending ones of equal or higher priority
        (those would be served first), spread over all cores.
        """
        ahead = [e for p, e in self.pending.values() if p >= priority]
        if len(self.running) + len(ahead) < self.vm.vcpus:
            return 0.0
        return (self.remaining_running_work() + sum(ahead)) / self.vm.vcpus


@dataclass
class Estimates:
    """Per-VM predictions for placing one task (arrays of length V)."""

    feasible: np.ndarray
    transfer_time: np.ndarray
    wait_time: np.ndarray
    execution_time: np.ndarray
    finish_time: np.ndarray       # absolute predicted completion time
    execution_cost: np.ndarray
    egress_cost: np.ndarray

    @property
    def total_cost(self) -> np.ndarray:
        return self.execution_cost + self.egress_cost


class MultiCloudSimulator:
    """Event-driven simulator. One decision per arriving task."""

    def __init__(self, system: MultiCloudSystem,
                 reward_fn: Optional[Callable[[TaskOutcome], float]] = None,
                 num_priorities: int = 3) -> None:
        self.system = system
        self.reward_fn = reward_fn
        self.metrics = MetricsCollector(num_priorities)
        self.env: simpy.Environment = simpy.Environment()
        self.vms: List[VMRuntime] = []
        self.tasks: List[Task] = []
        self._next = 0
        self._reward_acc = 0.0
        self._active = 0

    # ------------------------------------------------------------------ episode control
    def reset(self, tasks: Sequence[Task]) -> None:
        self.env = simpy.Environment()
        self.vms = [VMRuntime(self.env, vm) for vm in self.system.vms]
        self.tasks = list(tasks)
        for t in self.tasks:
            t.reset_runtime_state()
        self._next = 0
        self._reward_acc = 0.0
        self._active = 0
        self.metrics.reset()

    @property
    def now(self) -> float:
        return float(self.env.now)

    @property
    def current_task(self) -> Optional[Task]:
        return self.tasks[self._next] if self._next < len(self.tasks) else None

    @property
    def done(self) -> bool:
        return self._next >= len(self.tasks)

    def advance_to_next_decision(self) -> Optional[Task]:
        """Run the simulation up to the next arrival and return that task."""
        task = self.current_task
        if task is None:
            return None
        if task.arrival_time > self.env.now:
            self.env.run(until=task.arrival_time)
        return task

    def decide(self, vm_id: Optional[int]) -> float:
        """Place the current task on ``vm_id`` (or reject it with ``None``).

        Returns the immediate reward (only rejections are rewarded at once;
        completed tasks are rewarded when they finish, see :meth:`pop_reward`).
        """
        task = self.current_task
        if task is None:
            raise RuntimeError("No task waiting for a decision")
        self._next += 1
        if vm_id is None or not self.system.vms[vm_id].can_host(task):
            return self._reject(task)
        rt = self.vms[vm_id]
        exec_time = rt.vm.execution_time(task)
        rt.pending[task.task_id] = (task.priority, exec_time)
        rt.assigned[task.task_id] = task
        task.assigned_vm = vm_id
        task.status = TaskStatus.IN_TRANSIT
        self._active += 1
        self.env.process(self._lifecycle(task, rt, exec_time))
        return 0.0

    def finish(self) -> None:
        """Run until every placed task has completed."""
        self.env.run()

    def pop_reward(self) -> float:
        """Reward earned by tasks completed since the last call."""
        r, self._reward_acc = self._reward_acc, 0.0
        return r

    # ------------------------------------------------------------------ predictions
    def estimates(self, task: Task) -> Estimates:
        """Predicted transfer, wait, run time, finish time and cost on every VM."""
        sysm, now = self.system, self.now
        V = sysm.num_vms
        feasible = np.zeros(V, bool)
        tr, wait, ex, cost, egress = (np.zeros(V) for _ in range(5))
        for i, rt in enumerate(self.vms):
            vm = rt.vm
            feasible[i] = vm.can_host(task)
            tr[i] = sysm.network.task_transfer_time(task, vm.cloud_id)
            wait[i] = max(0.0, rt.estimated_wait(task.priority) - tr[i])
            ex[i] = vm.execution_time(task)
            cost[i] = vm.execution_cost(task)
            egress[i] = sysm.network.task_egress_cost(task, vm.cloud_id)
        return Estimates(feasible, tr, wait, ex, now + tr + wait + ex, cost, egress)

    # ------------------------------------------------------------------ internals
    def _reject(self, task: Task) -> float:
        task.status = TaskStatus.REJECTED
        outcome = TaskOutcome(task.task_id, task.priority, task.source_cloud,
                              task.arrival_time, task.deadline, rejected=True)
        self.metrics.record(outcome)
        return self.reward_fn(outcome) if self.reward_fn else 0.0

    def _lifecycle(self, task: Task, rt: VMRuntime, exec_time: float):
        env, vm = self.env, rt.vm
        transfer = self.system.network.task_transfer_time(task, vm.cloud_id)
        if transfer > 0:
            yield env.timeout(transfer)
        task.status = TaskStatus.QUEUED
        # SimPy serves smaller numbers first, so negate the priority.
        with rt.cores.request(priority=-task.priority) as core:
            yield core
            mem, disk = to_mb(task.memory_gb), to_mb(task.disk_gb)
            if mem > 0:
                yield rt.memory.get(mem)
            if disk > 0:
                yield rt.disk.get(disk)
            rt.pending.pop(task.task_id, None)
            task.status = TaskStatus.RUNNING
            task.start_time = env.now
            rt.running[task.task_id] = env.now + exec_time
            yield env.timeout(exec_time)
            rt.running.pop(task.task_id, None)
            rt.busy_time += exec_time
            if mem > 0:
                yield rt.memory.put(mem)
            if disk > 0:
                yield rt.disk.put(disk)
        task.finish_time = env.now
        task.status = TaskStatus.COMPLETED
        rt.assigned.pop(task.task_id, None)
        self._active -= 1
        outcome = TaskOutcome(
            task.task_id, task.priority, task.source_cloud, task.arrival_time, task.deadline,
            rejected=False, vm_id=vm.vm_id, cloud_id=vm.cloud_id,
            start_time=task.start_time, finish_time=task.finish_time,
            transfer_time=transfer, execution_time=exec_time,
            execution_cost=vm.execution_cost(task),
            egress_cost=self.system.network.task_egress_cost(task, vm.cloud_id))
        self.metrics.record(outcome)
        if self.reward_fn:
            self._reward_acc += self.reward_fn(outcome)
