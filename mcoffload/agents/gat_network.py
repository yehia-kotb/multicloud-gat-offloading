"""Heterogeneous graph-attention actor-critic network."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch_geometric.nn import GATConv, GATv2Conv, HeteroConv, global_mean_pool
from torch_geometric.utils import scatter, to_dense_batch

from ..config import ModelConfig
from ..env.graph import CLOUD_CLOUD, EDGE_TYPES, EDGE_TYPES_WITH_ATTR, JOB_EDGE_TYPES


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(),
                         nn.Linear(hidden, hidden), nn.ELU(),
                         nn.Linear(hidden, out_dim))


class HeteroGATEncoder(nn.Module):
    """Stack of heterogeneous GAT layers with residual connections.

    Each edge type has its own attention layer; messages arriving at a node
    from different edge types are summed. Edge features (task-VM
    predictions, cloud-cloud latency/egress) enter the attention scores.

    Ablation switches (``ModelConfig``): ``encoder="gat1"`` uses the original
    GAT attention instead of GATv2, ``use_edge_features=False`` removes edge
    features from attention, ``use_cloud_links=False`` drops the
    cloud-to-cloud edges.

    V2: with ``queue_nodes`` (and ``"job"`` in ``dims``) the encoder also has
    a ``job`` node type and the job<->VM edge types.
    """

    def __init__(self, dims: Dict[str, int], config: ModelConfig) -> None:
        super().__init__()
        h, heads = config.hidden_dim, config.heads
        if h % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.node_types = ("task", "vm", "cloud")
        if config.queue_nodes and "job" in dims:
            self.node_types += ("job",)
        self.input_proj = nn.ModuleDict({nt: nn.Linear(dims[nt], h) for nt in self.node_types})
        conv_cls = GATConv if config.encoder == "gat1" else GATv2Conv
        self.edge_types = [et for et in EDGE_TYPES
                           if config.use_cloud_links or et != CLOUD_CLOUD]
        if "job" in self.node_types:
            self.edge_types += JOB_EDGE_TYPES
        self.attr_types = ({et: k for et, k in EDGE_TYPES_WITH_ATTR.items() if et in self.edge_types}
                           if config.use_edge_features else {})
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config.num_layers):
            convs = {}
            for et in self.edge_types:
                edge_dim = dims[self.attr_types[et]] if et in self.attr_types else None
                convs[et] = conv_cls((h, h), h // heads, heads=heads, edge_dim=edge_dim,
                                     add_self_loops=False, dropout=config.dropout)
            self.layers.append(HeteroConv(convs, aggr="sum"))
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(h) for nt in self.node_types}))
        self.act = nn.ELU()

    def edge_attr_dict(self, batch) -> Dict[Tuple[str, str, str], torch.Tensor]:
        return {et: batch[et].edge_attr for et in self.attr_types}

    def forward(self, batch, num_layers: int = None) -> Dict[str, torch.Tensor]:
        h = {nt: self.input_proj[nt](batch[nt].x) for nt in self.node_types}
        edge_index = {et: ei for et, ei in batch.edge_index_dict.items() if et in self.edge_types}
        edge_attr = self.edge_attr_dict(batch)
        layers = list(zip(self.layers, self.norms))[:num_layers]
        for conv, norms in layers:
            out = conv(h, edge_index, edge_attr_dict=edge_attr)
            h = {nt: norms[nt](h[nt] + self.act(out[nt])) if nt in out else h[nt]
                 for nt in h}
        return h


class MLPEncoder(nn.Module):
    """Ablation encoder: the same per-node layers without any message passing,
    so each node only sees its own features."""

    def __init__(self, dims: Dict[str, int], config: ModelConfig) -> None:
        super().__init__()
        h = config.hidden_dim
        self.layers = nn.ModuleDict({nt: _mlp(dims[nt], h, h) for nt in ("task", "vm", "cloud")})

    def forward(self, batch, num_layers: int = None) -> Dict[str, torch.Tensor]:
        return {nt: self.layers[nt](batch[nt].x) for nt in ("task", "vm", "cloud")}


ENCODERS = {"gat": HeteroGATEncoder, "gat1": HeteroGATEncoder, "mlp": MLPEncoder}


class GATActorCritic(nn.Module):
    """Scores every VM for the current task, plus a 'reject' option, and
    estimates the state value.

    Output logits have shape ``[B, V_max + 1]``: positions ``0..V_max-1`` are
    VMs (padded with -inf for smaller graphs or infeasible VMs) and the last
    position is *reject*.
    """

    def __init__(self, dims: Dict[str, int], config: ModelConfig) -> None:
        super().__init__()
        h = config.hidden_dim
        if config.encoder not in ENCODERS:
            raise ValueError(f"Unknown encoder '{config.encoder}'. Options: {sorted(ENCODERS)}")
        self.encoder = ENCODERS[config.encoder](dims, config)
        self.use_pair = config.scorer_pair_features
        self.vm_scorer = _mlp(2 * h + (dims["pair"] if self.use_pair else 0), h, 1)
        self.reject_head = _mlp(2 * h, h, 1)
        self.value_head = _mlp(3 * h, h, 1)
        # V2: learned scale of the EarliestFinish prior added to VM scores
        self.prior_scale = (nn.Parameter(torch.tensor(float(config.prior_init)))
                            if config.residual_prior else None)
        if config.residual_prior:
            # Corrections start at zero and rejecting starts unlikely, so the
            # untrained policy already behaves like EarliestFinish.
            for head in (self.vm_scorer, self.reject_head):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            nn.init.constant_(self.reject_head[-1].bias, -float(config.prior_init))

    @staticmethod
    def heuristic_prior(pair: torch.Tensor, feasible: torch.Tensor,
                        vm_batch: torch.Tensor) -> torch.Tensor:
        """Minus the predicted time to finish (run + transfer + wait) relative to
        the task's deadline budget, shifted so that the best feasible VM of each
        graph scores 0: the VM EarliestFinish would choose scores highest, and
        the reject option is not pushed up or down."""
        prior = -(pair[:, 0] + pair[:, 1] + pair[:, 2])
        masked = prior.masked_fill(~feasible, float("-inf"))
        best = scatter(masked, vm_batch, dim=0, reduce="max")
        best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
        return prior - best[vm_batch]

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(batch)
        vm_batch = batch["vm"].batch
        cloud_batch = batch["cloud"].batch
        h_task = h["task"]                                    # [B, h] (one task per graph)
        parts = [h["vm"], h_task[vm_batch]] + ([batch["vm"].pair] if self.use_pair else [])
        vm_in = torch.cat(parts, dim=-1)
        vm_scores = self.vm_scorer(vm_in).squeeze(-1)         # [N_vm]
        if self.prior_scale is not None:
            vm_scores = vm_scores + self.prior_scale * self.heuristic_prior(
                batch["vm"].pair, batch["vm"].feasible, vm_batch)
        vm_scores = vm_scores.masked_fill(~batch["vm"].feasible, float("-inf"))
        dense, _ = to_dense_batch(vm_scores, vm_batch, fill_value=float("-inf"))

        pooled_vm = global_mean_pool(h["vm"], vm_batch, size=h_task.size(0))
        pooled_cloud = global_mean_pool(h["cloud"], cloud_batch, size=h_task.size(0))
        reject = self.reject_head(torch.cat([h_task, pooled_vm], dim=-1))     # [B, 1]
        logits = torch.cat([dense, reject], dim=-1)
        value = self.value_head(torch.cat([h_task, pooled_vm, pooled_cloud], -1)).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def attention_weights(self, batch, edge_type) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention of the last layer for one edge type, averaged over heads.

        Use it to show, e.g., which clouds the model attends to
        (``("cloud", "link", "cloud")``) or which VMs it considers for a task
        (``("task", "compatible", "vm")``).
        """
        enc = self.encoder
        if not isinstance(enc, HeteroGATEncoder):
            raise TypeError("attention_weights needs the 'gat' encoder")
        h = enc(batch, num_layers=len(enc.layers) - 1)
        conv = enc.layers[-1].convs[edge_type]
        src, _, dst = edge_type
        if edge_type not in enc.edge_types:
            raise ValueError(f"{edge_type} is not used by this model")
        kwargs = {}
        if edge_type in enc.attr_types:
            kwargs["edge_attr"] = batch[edge_type].edge_attr
        _, (index, alpha) = conv((h[src], h[dst]), batch[edge_type].edge_index,
                                 return_attention_weights=True, **kwargs)
        return index, alpha.mean(dim=-1)
