"""Experiment configuration as nested dataclasses, loadable from / savable to JSON."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, get_type_hints

T = TypeVar("T")


# --------------------------------------------------------------------------- infrastructure
@dataclass
class VMTypeConfig:
    """An instance type in the VM catalogue.

    The defaults are real instance types with on-demand Linux list prices
    for US regions (USD/hour) as known in mid-2026. Prices change and vary
    by region: check them with the AWS Price List API, the Azure Retail
    Prices API or the Google Cloud Billing Catalog API before publishing,
    and record the date you used.

    ``cpu_speed`` is per-core speed relative to a general-purpose core
    (compute-optimised families run at higher clock speeds).
    """

    name: str
    provider: str
    vcpus: int
    cpu_speed: float
    memory_gb: float
    disk_gb: float
    price_per_hour: float


@dataclass
class CloudConfig:
    """A cloud region. ``price_multiplier`` adjusts US list prices to the region."""

    name: str
    provider: str
    region: str
    latitude: float
    longitude: float
    egress_price_per_gb: float = 0.09
    price_multiplier: float = 1.0
    vms: int = 8


def _default_vm_types() -> List[VMTypeConfig]:
    # disk_gb = attached volume assumed per VM (block storage is billed separately)
    return [
        VMTypeConfig("m5.large", "aws", 2, 1.0, 8.0, 50.0, 0.096),
        VMTypeConfig("m5.xlarge", "aws", 4, 1.0, 16.0, 100.0, 0.192),
        VMTypeConfig("m5.2xlarge", "aws", 8, 1.0, 32.0, 200.0, 0.384),
        VMTypeConfig("c5.2xlarge", "aws", 8, 1.2, 16.0, 100.0, 0.340),
        VMTypeConfig("r5.xlarge", "aws", 4, 1.0, 32.0, 100.0, 0.252),
        VMTypeConfig("D2s_v5", "azure", 2, 1.0, 8.0, 50.0, 0.096),
        VMTypeConfig("D4s_v5", "azure", 4, 1.0, 16.0, 100.0, 0.192),
        VMTypeConfig("D8s_v5", "azure", 8, 1.0, 32.0, 200.0, 0.384),
        VMTypeConfig("F8s_v2", "azure", 8, 1.2, 16.0, 100.0, 0.338),
        VMTypeConfig("E4s_v5", "azure", 4, 1.0, 32.0, 100.0, 0.252),
        VMTypeConfig("n2-standard-2", "gcp", 2, 1.0, 8.0, 50.0, 0.097),
        VMTypeConfig("n2-standard-4", "gcp", 4, 1.0, 16.0, 100.0, 0.194),
        VMTypeConfig("n2-standard-8", "gcp", 8, 1.0, 32.0, 200.0, 0.389),
        VMTypeConfig("c2-standard-8", "gcp", 8, 1.25, 32.0, 100.0, 0.418),
        VMTypeConfig("n2-highmem-4", "gcp", 4, 1.0, 32.0, 100.0, 0.262),
    ]


def _default_clouds() -> List[CloudConfig]:
    # Internet egress list prices for the first pricing tier (USD/GB).
    return [
        CloudConfig("aws-us-east-1", "aws", "N. Virginia", 38.9, -77.4, 0.09),
        CloudConfig("azure-westeurope", "azure", "Netherlands", 52.4, 4.9, 0.087),
        CloudConfig("gcp-asia-southeast1", "gcp", "Singapore", 1.35, 103.8, 0.12),
        CloudConfig("azure-uaenorth", "azure", "Dubai", 25.3, 55.3, 0.12),
    ]


# Further regions for experiments with more clouds (egress: first-tier list
# prices, approximate; check them before publishing).
EXTRA_CLOUDS: List[CloudConfig] = [
    CloudConfig("aws-eu-central-1", "aws", "Frankfurt", 50.1, 8.7, 0.09),
    CloudConfig("gcp-us-central1", "gcp", "Iowa", 41.3, -95.9, 0.12),
    CloudConfig("aws-ap-south-1", "aws", "Mumbai", 19.1, 72.9, 0.1093),
    CloudConfig("gcp-europe-west1", "gcp", "Belgium", 50.4, 3.8, 0.12),
    CloudConfig("azure-southafricanorth", "azure", "Johannesburg", -26.2, 28.0, 0.12),
    CloudConfig("aws-sa-east-1", "aws", "Sao Paulo", -23.5, -46.6, 0.15),
]


@dataclass
class InfrastructureConfig:
    clouds: List[CloudConfig] = field(default_factory=_default_clouds)
    vm_types: List[VMTypeConfig] = field(default_factory=_default_vm_types)
    num_services: int = 8
    num_os: int = 3
    services_per_vm: Tuple[int, int] = (3, 6)
    min_vms_per_service: int = 2
    # Measured RTT matrix in ms (rows/columns = cloud names). None = estimate
    # from distance, which is only for testing: use measured values in papers.
    latency_csv: Optional[str] = "data/latency_rtt_ms.csv"
    bandwidth_csv: Optional[str] = None
    inter_bandwidth_mbps: float = 1000.0


# --------------------------------------------------------------------------- workload
@dataclass
class DeadlineConfig:
    """Deadline = arrival + slack * (reference run time), slack ~ U(range[priority])."""

    slack_ranges: List[Tuple[float, float]] = field(
        default_factory=lambda: [(2.5, 6.0), (1.8, 4.0), (1.3, 2.5)])
    min_relative_deadline: float = 1.0


@dataclass
class WorkloadConfig:
    """Where tasks come from.

    ``kind`` is one of ``"synthetic"``, ``"google2011"`` or ``"csv"``.
    """

    kind: str = "google2011"
    tasks_per_episode: int = 300
    num_priorities: int = 3
    priority_probs: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2])
    target_utilization: float = 0.7
    mean_cpu_work: float = 40.0
    cpu_work_sigma: float = 0.9
    mean_memory_gb: float = 3.0
    mean_disk_gb: float = 10.0
    mean_data_size_mb: float = 50.0
    max_services_per_task: int = 3
    os_requirement_prob: float = 0.5
    # trace / csv options
    trace_paths: List[str] = field(default_factory=lambda: [
        "data/google2011/task_events/part-00000-of-00500.csv.gz"])
    constraint_paths: List[str] = field(default_factory=lambda: [
        "data/google2011/task_constraints/part-00000-of-00500.csv.gz"])
    reference_memory_gb: float = 64.0
    reference_disk_gb: float = 200.0
    time_scale: float = 0.0   # 0 = rescale trace arrivals to target_utilization
    min_cpu_work: float = 1.0
    max_cpu_work: float = 600.0


# --------------------------------------------------------------------------- RL
@dataclass
class RewardConfig:
    """Per-task reward, weighted by priority.

    completed: w_p * (bonus if met else -miss_penalty)
               - latency_weight * response / relative_deadline
               - cost_weight * cost / cost_scale
    rejected:  -w_p * reject_penalty
    """

    priority_weights: List[float] = field(default_factory=lambda: [1.0, 2.0, 4.0])
    deadline_bonus: float = 1.0
    miss_penalty: float = 2.0
    reject_penalty: float = 3.0
    latency_weight: float = 0.5
    cost_weight: float = 0.5
    cost_scale: Optional[float] = None   # None = estimated automatically


@dataclass
class ModelConfig:
    """Network settings. ``use_edge_features`` to ``scorer_pair_features`` exist
    for ablation studies; the fields after them belong to V2 and are off by
    default, so V1 runs and checkpoints behave exactly as before.

    encoder: "gat" (GATv2, proposed), "gat1" (original GAT attention) or
             "mlp" (no message passing).
    use_edge_features: feed task-VM and cloud-cloud edge features into attention.
    use_cloud_links: keep the cloud-to-cloud link edges in message passing.
    scorer_pair_features: give the VM scorer the simulator's per-VM predictions
                          (predicted run/transfer/wait time, slack, cost) directly.

    V2:
    queue_nodes: tasks already placed on a VM (in transit, queued or running)
                 become ``job`` nodes linked to their VM, so attention can see
                 who is ahead in each ready queue and who the new task would
                 overtake. Only graph encoders can use them.
    max_jobs_per_vm: at most this many job nodes per VM (waiting tasks first,
                 highest priority first, then running tasks).
    residual_prior: add ``scale * prior`` to every VM score, where the prior
                 ranks VMs like the EarliestFinish heuristic (earlier predicted
                 finish = higher). The network then learns corrections to the
                 heuristic instead of a ranking from scratch. ``scale`` is
                 learned and starts at ``prior_init``.
    """

    encoder: str = "gat"
    hidden_dim: int = 128
    heads: int = 4
    num_layers: int = 3
    dropout: float = 0.0
    use_edge_features: bool = True
    use_cloud_links: bool = True
    scorer_pair_features: bool = True
    # V2
    queue_nodes: bool = False
    max_jobs_per_vm: int = 8
    residual_prior: bool = False
    prior_init: float = 5.0


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    total_steps: int = 200_000
    # evaluation and early stopping (needs an evaluation environment)
    eval_every_updates: int = 5
    eval_episodes: int = 5
    early_stop_patience: int = 5      # evaluations without improvement; 0 = off
    early_stop_min_delta: float = 0.005  # relative improvement that counts (0.5%)
    # V2 (used by TrainerV2 only)
    num_envs: int = 1                 # environments stepped in parallel; one batched forward pass
    lr_decay: bool = False            # linear learning-rate decay to 0 over total_steps
    bc_episodes: int = 0              # behaviour-cloning warm start: teacher episodes (0 = off)
    bc_epochs: int = 10
    bc_teacher: str = "EarliestFinish"


@dataclass
class ExperimentConfig:
    """``seed`` controls training (network initialisation, episode order);
    ``system_seed`` controls which VMs each cloud gets. Keep ``system_seed``
    fixed when you repeat training with several seeds."""

    seed: int = 0
    system_seed: int = 0
    version: str = "v1"   # "v2" trains with TrainerV2 (see ExperimentConfig.as_v2)
    infrastructure: InfrastructureConfig = field(default_factory=InfrastructureConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    deadline: DeadlineConfig = field(default_factory=DeadlineConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    # ------------------------------------------------------------------ JSON I/O
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return _from_dict(cls, data)

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def with_num_clouds(self, num_clouds: int) -> "ExperimentConfig":
        """Copy of this config with the first ``num_clouds`` regions of the
        default list followed by :data:`EXTRA_CLOUDS`."""
        cfg = ExperimentConfig.from_dict(self.to_dict())
        pool = list(cfg.infrastructure.clouds)
        names = {c.name for c in pool}
        pool += [CloudConfig(**dataclasses.asdict(c)) for c in EXTRA_CLOUDS if c.name not in names]
        if not 1 <= num_clouds <= len(pool):
            raise ValueError(f"num_clouds must be between 1 and {len(pool)}")
        vms = cfg.infrastructure.clouds[0].vms if cfg.infrastructure.clouds else 8
        cfg.infrastructure.clouds = pool[:num_clouds]
        for c in cfg.infrastructure.clouds:
            c.vms = vms
        return cfg

    def as_v2(self, total_steps: int = 1_000_000, num_envs: int = 8) -> "ExperimentConfig":
        """Copy of this config with the V2 settings: queue nodes, heuristic
        residual scoring, behaviour-cloning warm start from EarliestFinish,
        parallel environments, learning-rate decay and a longer budget.
        Everything else (system, workload, reward, network size) is kept, so
        V1 and V2 results are directly comparable."""
        cfg = ExperimentConfig.from_dict(self.to_dict())
        cfg.version = "v2"
        cfg.model.queue_nodes = True
        cfg.model.residual_prior = True
        p = cfg.ppo
        p.total_steps = total_steps
        p.num_envs = num_envs
        p.rollout_steps = 4096
        p.minibatch_size = 512
        p.lr_decay = True
        p.bc_episodes = 30
        p.eval_every_updates = 10
        p.eval_episodes = 10
        p.early_stop_patience = 8
        return cfg

    @classmethod
    def synthetic(cls, **overrides: Any) -> "ExperimentConfig":
        """Config that needs no downloaded files (for tests and quick checks)."""
        cfg = cls(**overrides)
        cfg.workload.kind = "synthetic"
        cfg.workload.time_scale = 1.0
        cfg.infrastructure.latency_csv = None
        return cfg


def _from_dict(cls: Type[T], data: Any) -> T:
    """Recursively build a dataclass from a (possibly partial) dict."""
    if not dataclasses.is_dataclass(cls) or not isinstance(data, dict):
        return data
    hints = get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        kwargs[f.name] = _convert(hints[f.name], data[f.name])
    return cls(**kwargs)


def _convert(tp: Any, value: Any) -> Any:
    origin = getattr(tp, "__origin__", None)
    args = getattr(tp, "__args__", ())
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value)
    if origin in (list, List) and args:
        return [_convert(args[0], v) for v in value]
    if origin in (tuple, Tuple) and args:
        return tuple(value)
    if origin is not None and type(None) in args:  # Optional[X]
        inner = [a for a in args if a is not type(None)][0]
        return None if value is None else _convert(inner, value)
    return value
