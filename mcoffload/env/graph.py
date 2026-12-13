"""Builds a PyTorch Geometric heterogeneous graph from an observation.

Node types: ``task`` (1 node, the task to place), ``vm``, ``cloud``.

Edge types (each with a reverse edge so information flows both ways):

* ``task --compatible--> vm``  only to VMs that can host the task; edge
  features = predicted run/transfer/wait time, slack, cost, egress.
* ``vm --in--> cloud``         membership.
* ``cloud --link--> cloud``    every ordered pair; edge features = RTT, egress price.

V2: if the observation holds ``job`` rows (``ModelConfig.queue_nodes``), a
``job`` node type is added with ``job --on--> vm`` and ``vm --hosts--> job``
edges, so attention sees the tasks waiting or running on each VM.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData

from .features import Topology

TASK_VM = ("task", "compatible", "vm")
VM_TASK = ("vm", "rev_compatible", "task")
VM_CLOUD = ("vm", "in", "cloud")
CLOUD_VM = ("cloud", "has", "vm")
CLOUD_CLOUD = ("cloud", "link", "cloud")
JOB_VM = ("job", "on", "vm")
VM_JOB = ("vm", "hosts", "job")
EDGE_TYPES = [TASK_VM, VM_TASK, VM_CLOUD, CLOUD_VM, CLOUD_CLOUD]
JOB_EDGE_TYPES = [JOB_VM, VM_JOB]
EDGE_TYPES_WITH_ATTR = {TASK_VM: "pair", VM_TASK: "pair", CLOUD_CLOUD: "link"}


class GraphBuilder:
    """Converts observation dicts into :class:`HeteroData` graphs."""

    def __init__(self, topology: Topology) -> None:
        self.topology = topology
        V = topology.num_vms
        vm_idx = torch.arange(V, dtype=torch.long)
        cloud_idx = torch.as_tensor(topology.vm_cloud, dtype=torch.long)
        self._vm_cloud = torch.stack([vm_idx, cloud_idx])
        self._cloud_vm = torch.stack([cloud_idx, vm_idx])
        self._link_index = torch.as_tensor(topology.link_index, dtype=torch.long)
        self._link_attr = torch.as_tensor(topology.link_attr, dtype=torch.float32)

    def build(self, obs: Dict[str, np.ndarray]) -> HeteroData:
        data = HeteroData()
        data["task"].x = torch.as_tensor(obs["task"], dtype=torch.float32)
        data["vm"].x = torch.as_tensor(obs["vm"], dtype=torch.float32)
        data["cloud"].x = torch.as_tensor(obs["cloud"], dtype=torch.float32)

        pair = torch.as_tensor(obs["pair"], dtype=torch.float32)
        mask = torch.as_tensor(obs["action_mask"], dtype=torch.bool)
        feasible = mask[:-1]
        data["vm"].pair = pair              # per-VM edge features (dense, for the actor)
        data["vm"].feasible = feasible

        vms = feasible.nonzero(as_tuple=False).view(-1)
        zeros = torch.zeros_like(vms)
        data[TASK_VM].edge_index = torch.stack([zeros, vms])
        data[TASK_VM].edge_attr = pair[vms]
        data[VM_TASK].edge_index = torch.stack([vms, zeros])
        data[VM_TASK].edge_attr = pair[vms]
        data[VM_CLOUD].edge_index = self._vm_cloud
        data[CLOUD_VM].edge_index = self._cloud_vm
        data[CLOUD_CLOUD].edge_index = self._link_index
        data[CLOUD_CLOUD].edge_attr = self._link_attr
        if "job" in obs:
            data["job"].x = torch.as_tensor(obs["job"], dtype=torch.float32)
            owner = torch.as_tensor(obs["job_vm"], dtype=torch.long)
            jobs = torch.arange(owner.numel(), dtype=torch.long)
            data[JOB_VM].edge_index = torch.stack([jobs, owner])
            data[VM_JOB].edge_index = torch.stack([owner, jobs])
        return data

    def batch(self, observations: Sequence[Dict[str, np.ndarray]]) -> Batch:
        return Batch.from_data_list([self.build(o) for o in observations])

    @staticmethod
    def collate(graphs: List[HeteroData]) -> Batch:
        return Batch.from_data_list(graphs)
